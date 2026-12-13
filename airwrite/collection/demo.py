"""Exercise Engine 1 without a camera. All outputs are marked synthetic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..images import render
from .core import DrawingRecorder,Observation
from .storage import DatasetStore
from .audit import audit_dataset
from .ui import build_panel


def create_demo(config,output):
    import cv2
    recorder = DrawingRecorder(config["recorder"])
    frame_id = 0
    now = 0.0

    def observe(point):
        nonlocal frame_id,now
        frame_id += 1
        now += .03
        recorder.observe(Observation(frame_id,now,now,(640,480),"synthetic-writer",point))

    observe((.35,.25))
    recorder.start()
    for x in np.linspace(.35,.85,35): observe((float(x),.25))
    recorder.pen_up()
    for y in np.linspace(.25,.3,5): observe((.60,float(y)))
    recorder.pen_down()
    for y in np.linspace(.25,.78,35): observe((.60,float(y)))
    candidate = recorder.finish()
    if candidate is None or not candidate.quality_ok:
        raise RuntimeError("Synthetic fixture did not pass the recorder quality gate")
    root = Path(output)
    root.mkdir(parents=True,exist_ok=True)
    store = DatasetStore(root/"raw")
    metadata = store.save(candidate,"T","demo_writer","demo_session",{
        "synthetic":True,"engine":"collection-v0.2","selection":"synthetic-replay","mode":"manual"})
    frame = np.full((480,640,3),(38,45,52),dtype=np.uint8)
    panel = build_panel(frame,recorder,"T","demo_writer","demo_session",store.counts(),"manual",
                        "Synthetic replay: no camera or real hand")
    cv2.imwrite(str(root/"collector_preview.png"),panel)
    render(candidate.strokes).save(root/"glyph_T.png")
    report = audit_dataset(root/"raw")
    (root/"audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if report["issues"]: raise RuntimeError(report["issues"])
    recorder.accepted()
    print(json.dumps({"metadata":str(metadata),"preview":str(root/"collector_preview.png"),
                      "valid_samples":report["valid_samples"],"synthetic":True},indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",default="config/collection.json")
    p.add_argument("--output",default="examples/collector_demo")
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    create_demo(config,args.output)


if __name__ == "__main__":
    main()
