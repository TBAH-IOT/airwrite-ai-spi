from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

from ..camera import LatestCamera
from ..data import CLASSES
from ..vision import HandDetector,gesture
from .controls import GestureControls
from .core import DrawingRecorder,Observation
from .storage import DatasetStore,identifier
from .ui import TITLE,build_panel


def load_collection_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or config["mode"] not in ("manual","gesture"):
        raise ValueError("Invalid collection config schema/mode")
    x0,y0,x1,y1 = config["roi"]
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("ROI must be normalized x0,y0,x1,y1")
    if not 0 < config["min_handedness_score"] <= 1:
        raise ValueError("Handedness score must be in (0,1]")
    if not 10 <= config["camera"]["max_frame_age_ms"] <= 2000:
        raise ValueError("Invalid frame age limit")
    DrawingRecorder(config["recorder"],config["camera"]["max_frame_age_ms"])
    return config


def pick_single_right(hands, mirror, min_score):
    # Multiple eligible right hands are ambiguous; never choose by confidence alone.
    expected = "Left" if mirror else "Right"
    eligible = [h for h in hands if h.side == expected and h.score >= min_score]
    if len(eligible) == 1:
        return eligible[0],"Right hand found"
    return None,"No confident right hand" if not eligible else "Multiple right hands: keep one writer in view"


def handle_key(key,recorder,store,label,writer,session,provenance,controls,mode,now):
    if key in (27,ord("q")):
        return label,False
    if key in (ord("r"),ord("c")):
        recorder.cancel()
        controls.reset()
    elif key in tuple(range(ord("1"),ord("6"))):
        if recorder.state == "READY":
            label = CLASSES[key-ord("1")]
            recorder.message = f"Selected label {label}"
        else:
            recorder.message = "Finish or discard this drawing before changing labels"
    elif key == ord("y") and recorder.state == "REVIEW":
        if not recorder.pending.quality_ok:
            recorder.message = "Quality rejected: discard and draw a new sample"
        else:
            try:
                path = store.save(recorder.pending,label,writer,session,provenance)
            except (OSError,ValueError) as error:
                recorder.message = f"Save failed: {type(error).__name__}; review is preserved"
                print(f"SAVE_FAILED {type(error).__name__}")
            else:
                recorder.accepted()
                print(f"SAVED {label} {path.name}")
    elif mode == "manual":
        if key == 32:
            recorder.toggle_pen(now)
        elif key in (10,13):
            recorder.finish(now)
    return label,True


def run(config,args):
    import cv2
    store = DatasetStore(args.data)
    recorder = DrawingRecorder(config["recorder"],config["camera"]["max_frame_age_ms"])
    controls = GestureControls(config["gestures"])
    model_path = Path(config["hand_model"])
    if not model_path.is_file():
        raise ValueError("Hand model missing. Run python tools/download_hand_model.py first")
    config_hash = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    provenance = {"engine":"collection-v0.2","mode":config["mode"],
                  "selection":"single_right_hand_collection","synthetic":False,
                  "mirror_input":config["camera"]["mirror_input"],"roi":config["roi"],
                  "config_sha256":config_hash,"hand_model_sha256":hashlib.sha256(model_path.read_bytes()).hexdigest()}
    counts = store.counts(args.writer,args.session)
    frame_id,label = 0,args.label
    hand_status = "Waiting for a camera frame"
    frame = None
    with ExitStack() as resources:
        detector = HandDetector(model_path)
        resources.callback(detector.close)
        camera = LatestCamera(config["camera"]["source"],config["camera"]["mirror_input"])
        resources.callback(camera.close)
        if not args.headless:
            cv2.namedWindow(TITLE,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(TITLE,1280,800)
            resources.callback(cv2.destroyAllWindows)
        while True:
            packet = camera.read(frame_id)
            now = time.monotonic()
            if packet is None:
                recorder.tick(now)
                if not camera.running:
                    print("CAMERA_ENDED: unsaved drawing is not committed")
                    break
            else:
                frame_id,captured_at,frame = packet
                hands = detector.detect(frame,config["roi"],captured_at)
                selected,hand_status = pick_single_right(hands,config["camera"]["mirror_input"],config["min_handedness_score"])
                now = time.monotonic()
                height,width = frame.shape[:2]
                point = None if selected is None else (float(selected.points[8,0]*width/height),float(selected.points[8,1]))
                g = "MISSING" if selected is None else gesture(selected,width/height)
                obs = Observation(frame_id,captured_at,now,(width,height),
                                  f"collection-{args.writer}",point,
                                  owner_verified=selected is not None,gesture=g)
                if config["mode"] == "gesture": controls.observe(recorder,obs)
                else: recorder.observe(obs)
                if now-captured_at > config["camera"]["max_frame_age_ms"]/1000:
                    hand_status = "Frame too old: recording paused"
            if args.headless:
                time.sleep(.01)
                continue
            if frame is not None:
                panel = build_panel(frame,recorder,label,args.writer,args.session,counts,config["mode"],hand_status)
                cv2.imshow(TITLE,panel)
            key = cv2.waitKey(10) & 0xFF
            previous_pending = recorder.pending
            label,keep_running = handle_key(key,recorder,store,label,args.writer,args.session,
                                            provenance,controls,config["mode"],time.monotonic())
            if previous_pending is not None and recorder.pending is None:
                counts = store.counts(args.writer,args.session)
            if not keep_running:
                break
            if cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE) < 1:
                break


def main():
    p = argparse.ArgumentParser(description="Engine 1: collect and review right-index air-written glyphs")
    p.add_argument("--config",default="config/collection.json")
    p.add_argument("--writer",required=True)
    p.add_argument("--session",required=True)
    p.add_argument("--label",choices=CLASSES,default="S")
    p.add_argument("--data",default="data/raw")
    p.add_argument("--source",help="Override camera index or RTSP source")
    p.add_argument("--mode",choices=["manual","gesture"])
    p.add_argument("--headless",action="store_true",help="Connection smoke check; no auto-accept/save")
    args = p.parse_args()
    try:
        identifier(args.writer,"writer")
        identifier(args.session,"session")
        config = load_collection_config(args.config)
        if args.source is not None: config["camera"]["source"] = args.source
        if args.mode is not None: config["mode"] = args.mode
        run(config,args)
    except KeyboardInterrupt:
        print("Stopped. Unaccepted drawing was not saved.")
    except (ValueError,OSError,RuntimeError) as error:
        p.exit(1,f"Collector error: {error}\n")


if __name__ == "__main__":
    main()
