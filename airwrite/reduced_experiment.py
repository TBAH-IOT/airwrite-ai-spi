"""Controlled Kaggle quota ablation using an unchanged held-out validation set."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter,defaultdict
from pathlib import Path

from .data import CLASSES,read_manifest


def choose_reduced_rows(rows,known_quota=100,unknown_quota=200,seed=42):
    if known_quota<1 or unknown_quota<22:raise ValueError('Need positive known quota and >=22 UNKNOWN examples')
    rng=random.Random(seed)
    selected=[dict(row) for row in rows if row['source']=='air']
    public=defaultdict(list)
    for row in rows:
        if row['source']=='kaggle':public[row['label']].append(row)
    for label in CLASSES[:4]:
        pool=sorted(public[label],key=lambda r:r['id'])
        if len(pool)<known_quota:raise ValueError(f'Not enough {label} in the original train split')
        rng.shuffle(pool);selected.extend(dict(row) for row in pool[:known_quota])
    negatives=defaultdict(list)
    for row in public['UNKNOWN']:negatives[row['source_letter']].append(row)
    letters=sorted(negatives)
    if len(letters)!=22:raise ValueError('Expected all 22 negative letters in the original train pool')
    for index,letter in enumerate(letters):
        quota=unknown_quota//22+(index<unknown_quota%22)
        pool=sorted(negatives[letter],key=lambda r:r['id'])
        if len(pool)<quota:raise ValueError(f'Not enough UNKNOWN/{letter}')
        rng.shuffle(pool);selected.extend(dict(row) for row in pool[:quota])
    selected.sort(key=lambda r:(r['source'],r['label'],r['id']))
    return selected


def prepare_experiment(original_train,original_val,output,known_quota=100,unknown_quota=200,seed=42):
    original_train,original_val,output=Path(original_train),Path(original_val),Path(output)
    full,validation=read_manifest(original_train),read_manifest(original_val)
    if any(r['split']!='train' for r in full) or any(r['split']!='val' for r in validation):
        raise ValueError('Use only the original train and validation manifests')
    reduced=choose_reduced_rows(full,known_quota,unknown_quota,seed)
    if {r['id'] for r in reduced}&{r['id'] for r in validation}:raise ValueError('ID leakage')
    if {r['sha256'] for r in reduced}&{r['sha256'] for r in validation}:raise ValueError('Image leakage')
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',reduced),('val',validation)]:
        stored=[]
        for row in rows:
            item={k:v for k,v in row.items() if k!='resolved_path'}
            item['path']=os.path.relpath(row['resolved_path'],output).replace('\\','/')
            stored.append(item)
        (output/f'{name}.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in stored),encoding='utf-8')
    report={'known_kaggle_training_quota':known_quota,'unknown_kaggle_training_quota':unknown_quota,
            'seed':seed,'original_train_count':len(full),'reduced_train_count':len(reduced),
            'train_source_classes':dict(Counter(f"{r['source']}/{r['label']}" for r in reduced)),
            'unknown_letters':dict(Counter(r['source_letter'] for r in reduced if r['label']=='UNKNOWN')),
            'validation_count':len(validation),'validation_ids_unchanged':True,'test_used':False,
            'original_manifest_sha256':hashlib.sha256(original_train.read_bytes()+original_val.read_bytes()).hexdigest(),
            'note':'100/200 are quotas selected from the existing training pool; existing validation/test are not downsized or merged into train.'}
    (output/'selection_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='data/development_splits/train.jsonl')
    p.add_argument('--val',default='data/development_splits/val.jsonl')
    p.add_argument('--output',default='data/experiments/k100_u200')
    a=p.parse_args()
    print(json.dumps(prepare_experiment(a.train,a.val,a.output),indent=2))


if __name__=='__main__':main()
