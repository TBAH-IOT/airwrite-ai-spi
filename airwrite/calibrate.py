from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .data import CLASSES


def operating_metrics(samples, threshold, margin, classes=None):
    classes=CLASSES if classes is None else classes
    counts = {"known":0,"unknown":0,"correct_accept":0,"wrong_accept":0,"unknown_accept":0}
    for row in samples:
        probs = row["probabilities"]
        if len(probs)!=len(classes):raise ValueError('Probability/class count mismatch')
        indices = sorted(range(len(classes)),key=lambda k:probs[k],reverse=True)
        guess = classes[indices[0]]
        accepted = guess != "UNKNOWN" and probs[indices[0]] >= threshold and probs[indices[0]]-probs[indices[1]] >= margin
        unknown = row["label"] == "UNKNOWN"
        counts["unknown" if unknown else "known"] += 1
        if accepted:
            if unknown:
                counts["unknown_accept"] += 1
            elif guess == row["label"]:
                counts["correct_accept"] += 1
            else:
                counts["wrong_accept"] += 1
    counts['known_reject']=counts['known']-counts['correct_accept']-counts['wrong_accept']
    counts['unknown_reject']=counts['unknown']-counts['unknown_accept']
    counts["known_accept_rate"] = counts["correct_accept"]/counts["known"] if counts['known'] else None
    counts["unknown_false_accept_rate"] = counts["unknown_accept"]/counts["unknown"] if counts['unknown'] else None
    counts["known_wrong_command_rate"] = counts["wrong_accept"]/counts["known"] if counts['known'] else None
    return counts


def source_operating_metrics(samples,threshold,margin,classes=None):
    return {source:operating_metrics([s for s in samples if s['source']==source],threshold,margin,classes)
            for source in sorted({s['source'] for s in samples})}


def select_operating_point(samples,max_unknown_far=.02,max_wrong_rate=.01,classes=None,per_source_unknown=False):
    candidates=[]
    thresholds=[i/100 for i in range(50,100)]+[.995,.999,.9995,.9999]
    for threshold in thresholds:
        for margin in (0,.05,.1,.15,.2,.25,.3,.35,.4,.5,.6,.7,.8,.9):
            overall=operating_metrics(samples,threshold,margin,classes)
            by_source=source_operating_metrics(samples,threshold,margin,classes)
            if overall['unknown_false_accept_rate'] is None:
                raise ValueError('Unknown validation examples are required for threshold selection')
            if overall['unknown_false_accept_rate']>max_unknown_far:continue
            if per_source_unknown and any(m['unknown_false_accept_rate'] is not None and
                    m['unknown_false_accept_rate']>max_unknown_far for m in by_source.values()):continue
            if any(m['known_wrong_command_rate'] is not None and m['known_wrong_command_rate']>max_wrong_rate
                   for m in by_source.values()):continue
            air,public=by_source.get('air'),by_source.get('kaggle')
            if air and public and air['known'] and public['known']:
                score=.7*air['known_accept_rate']+.3*public['known_accept_rate']
            else:score=overall['known_accept_rate']
            candidates.append((score,-overall['unknown_accept'],-overall['wrong_accept'],threshold,margin,overall,by_source))
    if not candidates or max(c[0] for c in candidates)==0:
        raise ValueError('No useful operating point meets validation error constraints')
    best=max(candidates,key=lambda c:c[:5])
    return {'acceptance_score':best[0],'threshold':best[3],'margin':best[4],
            'overall':best[5],'by_source':best[6]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions",default="runs/val_predictions.json")
    p.add_argument("--output",default="models/calibration.json")
    p.add_argument("--max-unknown-far",type=float,default=0.02)
    p.add_argument("--max-wrong-rate",type=float,default=0.01)
    p.add_argument("--confirm-real-validation",action="store_true")
    a = p.parse_args()
    report = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
    if report["split"] != "val":
        raise ValueError("Never select thresholds on the test split")
    samples = report["samples"]
    counts = Counter(s["label"] for s in samples)
    if set(counts) != set(CLASSES):
        raise ValueError("Validation must include all five classes")
    selected=select_operating_point(samples,a.max_unknown_far,a.max_wrong_rate)
    threshold,margin,m=selected['threshold'],selected['margin'],selected['overall']
    if a.confirm_real_validation and (
        report.get("smoke_test",False) or any(s["source"] != "air" for s in samples)
        or min(counts.values()) < 20):
        raise ValueError("Deployment needs a real model and >=20 real-air validation samples per class")
    result = {"checkpoint_sha256":report["checkpoint_sha256"],"threshold":threshold,"margin":margin,
              "deployment_confirmed":a.confirm_real_validation,"validation_counts":dict(counts),
              "validation_metrics":m,
              "validation_metrics_by_source":selected['by_source'],"scope":report.get('scope',[]),
              "air_unknown_validation_samples":sum(s['source']=='air' and s['label']=='UNKNOWN' for s in samples),
              "selection_policy":"70% air known correct acceptance + 30% public known correct acceptance; per-source wrong-command constraints",
              "note":"Observed validation error rates are not guarantees for unseen inputs."}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
