from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import CLASSES, GlyphDataset, metrics, read_manifest
from .model import build_model, model_hash, transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="models/experiments/personalized_v5/classifier.pt")
    p.add_argument("--manifest",default="data/splits/val.jsonl")
    p.add_argument("--output",default="runs/val_predictions.json")
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--threads",type=int,default=2)
    a = p.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from .train_engine import prediction_metrics
    torch.set_num_threads(a.threads)
    rows = read_manifest(a.manifest)
    roles = {r["split"] for r in rows}
    if len(roles) != 1 or not roles <= {"val","test"}:
        raise ValueError("Evaluate one held-out split")
    state = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if state["classes"] != CLASSES:
        raise ValueError("Class order mismatch")
    model = build_model().to(a.device)
    model.load_state_dict(state["state_dict"])
    model.eval()
    personal=None
    if 'personalization' in state:
        from .personalized_metric import PersonalizedMetric
        personal=PersonalizedMetric(state['personalization'],a.device)
    dataset = GlyphDataset(rows,transform())
    truth,predicted,samples = [],[],[]
    with torch.inference_mode():
        for x,y in DataLoader(dataset,batch_size=a.batch_size,num_workers=0):
            x=x.to(a.device)
            if personal is None:
                probabilities=model(x).softmax(1)
            else:
                features=model.avgpool(model.features(x)).flatten(1)
                logits,novelty=personal.apply(model.classifier(features),features)
                probabilities=logits.softmax(1)
                # Preserve the full engine's reject decision in the report.
                # These are operating probabilities, not raw CNN softmax.
                probabilities[~novelty['passed']]=0
                probabilities[~novelty['passed'],4]=1
            probabilities=probabilities.cpu().tolist()
            for target,probs in zip(y.tolist(),probabilities):
                row=rows[len(samples)]
                guess=max(range(5),key=lambda k:probs[k])
                truth.append(target);predicted.append(guess)
                samples.append({"id":row["id"],"label":row["label"],"source":row["source"],
                    "writer":row["writer"],"session":row["session"],"probabilities":probs,
                    "image_path":os.path.relpath(row['resolved_path'],Path(a.output).parent).replace('\\','/')})
    detailed=prediction_metrics(rows,truth,predicted)
    report = {"split":next(iter(roles)),"checkpoint_sha256":model_hash(a.checkpoint),
              "smoke_test":state.get("smoke_test",False),"metrics":metrics(truth,predicted),
              "metrics_by_source":detailed['by_source'],"selection_score":detailed['selection_score'],
              "scope":state.get('training_scope',[]),"class_order":CLASSES,
              "probability_semantics":"full personalization/novelty decision; veto mapped to UNKNOWN" if personal else "CNN softmax",
              "samples":samples}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({'split':report['split'],'overall':report['metrics'],
                     'by_source':report['metrics_by_source']},indent=2))


if __name__ == "__main__":
    main()
