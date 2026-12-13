"""Optional A-Z CSV importer. Local user-supplied CSV only; no dataset download."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from airwrite.images import normalize_external


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--output",default="data/raw")
    p.add_argument("--limit-per-class",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    if a.limit_per_class < 1:
        p.error("limit must be positive")
    rng = random.Random(a.seed)
    buckets = {c:[] for c in ("S","G","R","T","UNKNOWN")}
    seen = {c:0 for c in buckets}
    with open(a.csv,newline="",encoding="utf-8-sig") as f:
        for number,row in enumerate(csv.reader(f)):
            try:
                values = [int(v) for v in row]
            except ValueError:
                if number == 0:
                    continue
                raise
            if len(values) != 785 or not 0 <= values[0] < 26 or not all(0 <= v <= 255 for v in values[1:]):
                raise ValueError(f"Row {number}: expected numeric label 0..25 plus 784 pixels")
            letter = chr(ord("A")+values[0])
            label = letter if letter in buckets else "UNKNOWN"
            seen[label] += 1
            item = (number, values[1:])
            if len(buckets[label]) < a.limit_per_class:
                buckets[label].append(item)
            else:
                index = rng.randrange(seen[label])
                if index < a.limit_per_class:
                    buckets[label][index] = item
    for label,items in buckets.items():
        folder = Path(a.output)/label
        folder.mkdir(parents=True,exist_ok=True)
        for number,pixels in items:
            sample_id = f"kaggle-{number:07d}"
            path = folder/f"{sample_id}.png"
            image = Image.fromarray(np.asarray(pixels,dtype=np.uint8).reshape(28,28))
            normalize_external(image).save(path)
            metadata = {"id":sample_id,"label":label,"source":"kaggle",
                        "writer":"public-kaggle","session":"csv-v1"}
            path.with_suffix(".json").write_text(json.dumps(metadata),encoding="utf-8")
    print({label:len(items) for label,items in buckets.items()})
    print("Inspect polarity/orientation manually; external data is TRAIN only.")


if __name__ == "__main__":
    main()
