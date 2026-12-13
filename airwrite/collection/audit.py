from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from ..data import CLASSES
from ..images import RENDER_VERSION
from .storage import SCHEMA_VERSION, identifier


def validate_pair(path: Path) -> dict:
    row = json.loads(path.read_text(encoding="utf-8"))
    if row["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported sample schema")
    if row["label"] not in CLASSES or path.parent.name != row["label"] or path.stem != row["id"]:
        raise ValueError("ID/class does not match its path")
    identifier(row["writer"],"writer")
    identifier(row["session"],"session")
    if row["source"] != "air" or row["render_version"] != RENDER_VERSION:
        raise ValueError("Source/render version mismatch")
    if row["image"]["file"] != path.with_suffix(".png").name:
        raise ValueError("Image filename mismatch")
    png = path.with_suffix(".png")
    if hashlib.sha256(png.read_bytes()).hexdigest() != row["image"]["sha256"]:
        raise ValueError("PNG SHA-256 mismatch")
    with Image.open(png) as image:
        if image.size != (224,224) or image.mode != "L" or image.format != "PNG":
            raise ValueError("Expected grayscale 224x224 PNG")
        image.load()
    if row["image"]["width"] != 224 or row["image"]["height"] != 224 or row["image"]["mode"] != "L":
        raise ValueError("Image metadata mismatch")
    width,height = row["frame_size"]
    if width <= 0 or height <= 0 or not math.isfinite(row["duration"]) or row["duration"] <= 0:
        raise ValueError("Invalid duration or dimensions")
    count = 0
    for stroke in row["strokes"]:
        for x,y in stroke:
            if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= width/height and 0 <= y <= 1):
                raise ValueError("Trajectory coordinate is invalid")
            count += 1
    if count != row["quality"]["point_count"] or count < 1:
        raise ValueError("Point count mismatch")
    if len(row["raw_strokes_x_y_t"]) != len(row["strokes"]):
        raise ValueError("Raw/filtered stroke count mismatch")
    previous = -1.0
    for filtered,raw in zip(row["strokes"],row["raw_strokes_x_y_t"]):
        if len(filtered) != len(raw):
            raise ValueError("Raw/filtered point count mismatch")
        for x,y,t in raw:
            if not all(math.isfinite(v) for v in (x,y,t)) or not 0 <= x <= width/height or not 0 <= y <= 1:
                raise ValueError("Raw coordinate is invalid")
            if t < previous or t > row["duration"]+1e-6:
                raise ValueError("Raw timestamps are invalid")
            previous = t
    return row


def audit_dataset(root) -> dict:
    root = Path(root)
    counts = Counter({label:0 for label in CLASSES})
    groups = defaultdict(Counter)
    hashes = defaultdict(list)
    issues, warnings = [],[]
    synthetic = 0
    for path in sorted(root.glob("*/*.json")):
        try:
            row = validate_pair(path)
            counts[row["label"]] += 1
            groups[f"{row['writer']}/{row['session']}"][row["label"]] += 1
            hashes[row["image"]["sha256"]].append(str(path.relative_to(root)))
            synthetic += int(row.get("synthetic",False))
        except (OSError,ValueError,KeyError,TypeError) as error:
            issues.append({"file":str(path.relative_to(root)),"error":str(error)})
    for png in sorted(root.glob("*/*.png")):
        if not png.with_suffix(".json").is_file():
            issues.append({"file":str(png.relative_to(root)),"error":"orphan PNG: no JSON commit marker"})
    for pattern in ("*/.*.tmp","*/.*.lock",".*.lock"):
        for path in sorted(root.glob(pattern)):
            warnings.append({"file":str(path.relative_to(root)),"warning":"unfinished save artifact"})
    for digest,paths in hashes.items():
        if len(paths)>1:
            labels = {Path(p).parent.name for p in paths}
            if len(labels)>1:
                issues.append({"error":"identical image has conflicting class labels","sha256":digest,"files":paths})
            else:
                warnings.append({"warning":"identical rendered images","sha256":digest,"files":paths})
    if not root.is_dir():
        issues.append({"file":str(root),"error":"dataset directory does not exist"})
    return {"schema_version":SCHEMA_VERSION,"valid_samples":sum(counts.values()),
            "counts":dict(counts),"groups":{k:dict(v) for k,v in sorted(groups.items())},
            "synthetic_samples":synthetic,"issues":issues,"warnings":warnings}


def main():
    p = argparse.ArgumentParser(description="Read-only audit of collected PNG/JSON samples")
    p.add_argument("--data",default="data/raw")
    p.add_argument("--output")
    p.add_argument("--strict",action="store_true",help="Treat warnings as failure too")
    a = p.parse_args()
    report = audit_dataset(a.data)
    body = json.dumps(report,ensure_ascii=False,indent=2)
    print(body)
    if a.output:
        Path(a.output).parent.mkdir(parents=True,exist_ok=True)
        Path(a.output).write_text(body+"\n",encoding="utf-8")
    raise SystemExit(1 if report["issues"] or (a.strict and report["warnings"]) else 0)


if __name__ == "__main__":
    main()
