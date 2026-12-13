"""Tiny synthetic fixtures for software checks, never a handwriting dataset."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from airwrite.data import CLASSES
from airwrite.images import render
from airwrite.split import split_dataset


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",required=True)
    a = p.parse_args()
    root = Path(a.output)
    rng = np.random.default_rng(42)
    shapes = [
        [[(.8,.1),(.2,.1),(.1,.4),(.8,.6),(.8,.9),(.1,.9)]],
        [[(.8,.2),(.5,.1),(.2,.3),(.1,.7),(.4,.9),(.8,.8),(.8,.5),(.5,.5)]],
        [[(.2,.9),(.2,.1),(.7,.1),(.8,.4),(.2,.5),(.8,.9)]],
        [[(.1,.1),(.9,.1)],[(.5,.1),(.5,.9)]],
        [[(.1,.1),(.8,.8),(.2,.8),(.8,.2),(.2,.5)]]]
    for writer in range(3):
        for label,strokes in zip(CLASSES,shapes):
            for repeat in range(2):
                varied = [[tuple(np.asarray(p)+rng.normal(0,.02,2)) for p in s] for s in strokes]
                image = render(varied)
                sample_id = f"synthetic-{writer}-{label}-{repeat}"
                folder = root/"raw"/label
                folder.mkdir(parents=True,exist_ok=True)
                image.save(folder/f"{sample_id}.png")
                (folder/f"{sample_id}.json").write_text(json.dumps({
                    "id":sample_id,"label":label,"writer":f"fixture-{writer}","session":"test",
                    "source":"air","synthetic":True}),encoding="utf-8")
    report = split_dataset(root/"raw",root/"splits")
    print(json.dumps(report,indent=2))
    print("SYNTHETIC FIXTURES ONLY. Checkpoints trained on these are blocked from live deployment.")


if __name__ == "__main__":
    main()
