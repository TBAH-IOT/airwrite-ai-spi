from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from .data import CLASSES, GlyphDataset, metrics, read_manifest
from .images import RENDER_VERSION
from .model import build_model, transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/splits/train.jsonl")
    p.add_argument("--val", default="data/splits/val.jsonl")
    p.add_argument("--output", default="models/classifier.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--max-batches", type=int, default=0, help="Smoke test only; blocks live deployment")
    a = p.parse_args()
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    train_rows, val_rows = read_manifest(a.train), read_manifest(a.val)
    if any(r["split"] != "train" for r in train_rows) or any(r["split"] != "val" or r["source"] != "air" for r in val_rows):
        raise ValueError("Use training split and real-air validation split")
    if {r["sha256"] for r in train_rows} & {r["sha256"] for r in val_rows}:
        raise ValueError("Image leakage between training and validation")
    groups = Counter((r["label"],r["source"]) for r in train_rows)
    weights = [1/groups[(r["label"],r["source"])] for r in train_rows]
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    train = DataLoader(GlyphDataset(train_rows,transform(True)),batch_size=a.batch_size,
                       sampler=sampler,num_workers=a.workers)
    val = DataLoader(GlyphDataset(val_rows,transform()),batch_size=a.batch_size,num_workers=a.workers)
    model = build_model(pretrained=not a.no_pretrained).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.01)
    criterion = torch.nn.CrossEntropyLoss()
    best, stale, history = -1.0, 0, []
    output = Path(a.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(a.epochs):
        model.train()
        for step,(x,y) in enumerate(train):
            x,y = x.to(a.device),y.to(a.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x),y)
            loss.backward()
            optimizer.step()
            if a.max_batches and step+1 >= a.max_batches:
                break
        model.eval()
        truth,predicted = [],[]
        with torch.inference_mode():
            for x,y in val:
                predicted.extend(model(x.to(a.device)).argmax(1).cpu().tolist())
                truth.extend(y.tolist())
        score = metrics(truth,predicted)
        history.append({"epoch":epoch+1,**score})
        print(f"epoch={epoch+1} val_macro_f1={score['macro_f1']:.4f} val_accuracy={score['accuracy']:.4f}")
        if score["macro_f1"] > best:
            best,stale = score["macro_f1"],0
            torch.save({"state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        "classes":CLASSES,"render_version":RENDER_VERSION,
                        "smoke_test":bool(a.max_batches) or any(r.get("synthetic",False) for r in train_rows),"seed":a.seed,
                        "best_val_macro_f1":best},output)
        else:
            stale += 1
        if stale >= a.patience:
            break
    output.with_suffix(".training.json").write_text(json.dumps(history,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
