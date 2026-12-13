from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

from .data import CLASSES


def split_dataset(raw, output, by="writer", seed=42, public=None):
    raw, output = Path(raw).resolve(), Path(output).resolve()
    rows = []
    metadata_files = list(raw.glob("*/*.json"))
    if public is not None:
        public_root = Path(public).resolve()
        if public_root != raw:
            metadata_files.extend(public_root.glob("*/*.json"))
    for metadata_path in sorted(metadata_files):
        row = json.loads(metadata_path.read_text(encoding="utf-8"))
        image = metadata_path.with_suffix(".png")
        if not image.is_file() or row["label"] not in CLASSES:
            raise ValueError(f"Invalid pair: {metadata_path}")
        if not row.get("writer") or not row.get("session"):
            raise ValueError("Every sample requires writer and session metadata")
        row["path"] = os.path.relpath(image, output).replace("\\", "/")
        row["sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
        row["group"] = row["writer"] if by == "writer" else row["writer"]+"/"+row["session"]
        rows.append(row)
    groups = sorted({r["group"] for r in rows if r["source"] == "air"})
    if len(groups) < 3:
        raise ValueError("Need >=3 independent real-air writer/session groups for train/val/test")
    random.Random(seed).shuffle(groups)
    nval = max(1, round(len(groups)*0.15))
    ntest = max(1, round(len(groups)*0.15))
    assignment = {g:("val" if i < nval else "test" if i < nval+ntest else "train")
                  for i,g in enumerate(groups)}
    splits = {s:[] for s in ("train","val","test")}
    hashes = {}
    for row in rows:
        split = assignment[row["group"]] if row["source"] == "air" else "train"
        previous = hashes.get(row["sha256"])
        if previous is not None and previous != split:
            raise ValueError("Identical image occurs across splits; remove duplicate or recollect")
        hashes[row["sha256"]] = split
        row["split"] = split
        # Raw trajectories remain in sidecars; keep manifests compact.
        row.pop("strokes", None)
        row.pop("raw_strokes_x_y_t", None)
        splits[split].append(row)
    summary = {"seed":seed,"group_by":by,"groups":assignment,"counts":{}}
    for split, samples in splits.items():
        counts = Counter(r["label"] for r in samples)
        if set(counts) != set(CLASSES):
            raise ValueError(f"{split} is missing classes; collect all 5 labels in each group: {dict(counts)}")
        summary["counts"][split] = dict(counts)
    output.mkdir(parents=True, exist_ok=True)
    for split,samples in splits.items():
        (output/f"{split}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in samples),encoding="utf-8")
    (output/"split_report.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--output", default="data/splits")
    p.add_argument("--by", choices=["writer","session"], default="writer")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--public", default="data/public/kaggle_az",help="Public data is added to train only")
    a = p.parse_args()
    print(json.dumps(split_dataset(a.raw,a.output,a.by,a.seed,a.public),indent=2))


if __name__ == "__main__":
    main()
