from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

from .camera import LatestCamera
from .images import render
from .model import Classifier
from .protocol import DryTransport, SpiTransport, load_config
from .providers import DemoProvider
from .spi_engine import SpiEngine
from .stroke import StrokeRecorder, quality
from .vision import HandDetector, choose_owner, gesture


def provider_from_config(config):
    module, name = config["runtime"]["provider"].split(":")
    return getattr(importlib.import_module(module), name)(config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/reference.json")
    parser.add_argument("--spi", action="store_true", help="Enable real SPI; default is dry-run")
    parser.add_argument("--collect", choices=["S", "G", "R", "T", "UNKNOWN"])
    parser.add_argument("--writer", default="")
    parser.add_argument("--session", default="")
    parser.add_argument("--data", default="data/raw")
    parser.add_argument("--log", default="runs/events.jsonl")
    parser.add_argument("--headless", action="store_true", help="No GUI; use Ctrl-C to stop")
    args = parser.parse_args()
    if args.collect and (not args.writer or not args.session):
        parser.error("Collection requires --writer and --session for leakage-free splitting")
    if args.collect and args.spi:
        parser.error("Collection does not drive motors")
    config = load_config(args.config)
    provider = provider_from_config(config)
    demo = isinstance(provider, DemoProvider) or config["runtime"]["provider_is_demo"]
    if args.spi and (demo or config.get("mapping_confirmed") is not True):
        parser.error("Real SPI requires a real auth provider and confirmed teacher command mapping")
    classifier = None if args.collect else Classifier(
        config["runtime"]["classifier"], config["runtime"]["calibration"],
        config["runtime"]["device"], require_confirmed=args.spi)
    # Resolve models and validate provider before opening the physical bus.
    detector = HandDetector(config["runtime"]["hand_model"])
    camera = LatestCamera(config["runtime"]["source"], config["runtime"]["mirror_input"])
    transport = SpiTransport(config) if args.spi else DryTransport(verbose=False, history_limit=256)
    gate = SpiEngine(config, transport, Path(args.log).parent/'spi'/('hardware.sqlite3' if args.spi else 'runtime_dry_run.sqlite3'),
                     primary_model='runtime', mode='spi' if args.spi else 'dry_run')
    recorder = StrokeRecorder(config["stroke"])
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    log = open(args.log, "a", encoding="utf-8")
    frame_id, last_capture, target = 0, None, None
    last_track, last_hand = None, None
    status = "Hold index to start; pinch=pen up; fist=finish; open=reset"
    import cv2
    try:
        while True:
            packet = camera.read(frame_id)
            now = time.monotonic()
            if packet is None:
                usable = target is not None and last_capture is not None and target.usable(
                    frame_id, last_capture, now, config, require_wrist=not demo)
                gate.tick()
                if not usable:
                    gate.observe(None, now, now, authorized=False, owner_verified=False)
                    recorder.cancel()
                if not camera.running:
                    break
                if args.headless:
                    time.sleep(.01)
                elif cv2.waitKey(10) & 0xFF in (27, ord("q")):
                    break
                continue
            frame_id, last_capture, frame = packet
            # Providers must be nonblocking/bounded. A blocked provider lets the MCU watchdog stop.
            target = provider.process(frame, frame_id, last_capture)
            now = time.monotonic()
            usable = target is not None and target.usable(
                frame_id, last_capture, now, config, require_wrist=not demo)
            track = target.track_id if usable else None
            if track != last_track:
                if last_track is not None: gate.stop('target_changed')
                recorder.cancel()
                last_hand = None
                last_track = track
            if not usable: gate.observe(None, now, now, authorized=False, owner_verified=False)
            selected = None
            if usable:
                hands = detector.detect(frame, target.bbox, last_capture)
                selected = choose_owner(hands, target, config, demo, frame.shape[1]/frame.shape[0])
            now = time.monotonic()
            # Detection can be slow: freshness is rechecked before recording or heartbeats.
            usable = usable and target.usable(frame_id, last_capture, now, config, require_wrist=not demo)
            gate.observe(track, last_capture, target.valid_until if usable else now,
                         authorized=bool(usable), owner_verified=selected is not None,
                         source='local_demo' if demo else 'team_provider')
            if not usable:
                recorder.cancel()
            elif selected is None:
                recorder.update(now, "MISSING")
                if last_hand is not None and now-last_hand > config["runtime"]["max_hand_gap_ms"]/1000:
                    recorder.cancel()
            else:
                last_hand = now
                g = gesture(selected, frame.shape[1]/frame.shape[0])
                # x is scaled to y units so wide video does not distort glyph aspect ratio.
                p = selected.points[8]
                sample = recorder.update(now, g, (float(p[0]*frame.shape[1]/frame.shape[0]), float(p[1])))
                cv2.circle(frame, (int(p[0]*frame.shape[1]), int(p[1]*frame.shape[0])), 7, (0,255,0), -1)
                if sample is not None:
                    ok, reason = quality(sample, config["stroke"])
                    if not ok:
                        gate.stop('quality_rejected')
                        status = f"Rejected: {reason}"
                    else:
                        image = render(sample.strokes)
                        if args.collect:
                            folder = Path(args.data)/args.collect
                            folder.mkdir(parents=True, exist_ok=True)
                            path = folder/f"{sample.sample_id}.png"
                            image.save(path)
                            metadata = {"id":sample.sample_id, "label":args.collect,
                                        "writer":args.writer,"session":args.session,
                                        "source":"air", "strokes":sample.strokes,
                                        "duration":sample.duration, "track_id":track}
                            path.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
                            status = f"Saved {args.collect}: {sample.sample_id}"
                        else:
                            ticket = gate.ticket(track)
                            result = classifier.predict(image)
                            now = time.monotonic()
                            fresh = target.usable(frame_id, last_capture, now, config, require_wrist=not demo)
                            if not fresh: gate.observe(None, now, now, authorized=False, owner_verified=False)
                            decision = {**result, 'command_candidate':result['label'] if result['accepted'] else None,
                                        'checkpoint_sha256':classifier.calibration['checkpoint_sha256']}
                            dispatch = gate.submit_prediction({'sample_id':sample.sample_id,'quality_ok':ok,
                                                              'models':{'runtime':decision}},track,ticket)
                            sent = dispatch['outcome'] in ('simulated','tx_attempted')
                            event = {"sample_id":sample.sample_id,"track_id":track,
                                     "frame_id":frame_id,"result":result,"sent":sent,
                                     "dry_run":not args.spi,"spi":dispatch,"processing_ms":(now-last_capture)*1000,
                                     "monotonic":now,"unix_time":time.time()}
                            log.write(json.dumps(event)+"\n")
                            log.flush()
                            status = f"{result['label']} {result['score']:.3f} sent={sent} dry={not args.spi}"
            if not args.headless:
                cv2.putText(frame, f"{recorder.state} | {'DEMO' if demo else 'AUTH'}", (10,25),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,255), 2)
                cv2.putText(frame, status[:100], (10,50), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,255,255), 1)
                cv2.imshow("Airwrite | ESC quit | OPEN hand to reset", frame)
                canvas = render(recorder.strokes)
                import numpy as np
                cv2.imshow("Stroke canvas", np.asarray(canvas))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        try:
            gate.close()
        finally:
            camera.close()
            detector.close()
            log.close()
            if not args.headless:
                cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
