from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from PIL import Image

CLASSES = ["S", "G", "R", "T", "UNKNOWN"]


def read_manifest(path):
    path = Path(path)
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    for row in rows:
        if row["label"] not in CLASSES:
            raise ValueError("Unknown dataset label")
        row["resolved_path"] = str((path.parent / row["path"]).resolve())
        if not Path(row["resolved_path"]).is_file():
            raise ValueError(f"Missing sample {row['path']}")
    return rows


class GlyphDataset:
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["resolved_path"]) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, CLASSES.index(row["label"])


def metrics(truth, predicted):
    n = len(CLASSES)
    matrix = [[0]*n for _ in range(n)]
    for actual, guess in zip(truth, predicted):
        matrix[actual][guess] += 1
    f1 = []
    for i in range(n):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(n) if j != i)
        fn = sum(matrix[i][j] for j in range(n) if j != i)
        f1.append(2*tp/max(2*tp+fp+fn, 1))
    supported=[i for i in range(n) if sum(matrix[i])>0]
    return {"accuracy":sum(matrix[i][i] for i in range(n))/max(len(truth),1),
            "macro_f1":sum(f1)/n,"class_f1":dict(zip(CLASSES,f1)),
            "macro_f1_present_classes":sum(f1[i] for i in supported)/max(len(supported),1),
            "confusion_matrix":matrix,"class_order":CLASSES,
            "counts":dict(Counter(CLASSES[i] for i in truth))}
