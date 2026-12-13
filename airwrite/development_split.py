"""Explicit development split for the finalized one-session dataset.

Keeps strict writer/session split in airwrite.split unchanged. No new samples,
generated negatives or cross-split augmentation are introduced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter,defaultdict
from pathlib import Path

from .collection.audit import validate_pair
from .data import CLASSES


def prepare_development_split(raw,public,output,seed=42):
    raw,public,output=Path(raw).resolve(),Path(public).resolve(),Path(output).resolve()
    by_source=defaultdict(list)
    for root,source in ((raw,'air'),(public,'kaggle')):
        for path in sorted(root.glob('*/*.json')):
            row=json.loads(path.read_text(encoding='utf-8'))
            if source=='air': row=validate_pair(path)
            if row['source']!=source or row['label'] not in CLASSES:
                raise ValueError(f'Unexpected source/class: {path}')
            image=path.with_suffix('.png')
            digest=hashlib.sha256(image.read_bytes()).hexdigest()
            if source=='kaggle' and digest!=row['sha256']:raise ValueError('Public image hash mismatch')
            compact={key:row[key] for key in ('id','label','writer','session','source','synthetic')}
            compact.update({'path':os.path.relpath(image,output).replace('\\','/'),
                            'sha256':digest,'evaluation_scope':'same-session-development',
                            'created_at_utc':row.get('created_at_utc',''),
                            'source_letter':row.get('source_letter',row['label'])})
            by_source[(source,row['label'])].append(compact)
    if not by_source:raise ValueError('No samples')
    splits={role:[] for role in ('train','val','test')}
    rng=random.Random(seed)
    for (source,label),rows in sorted(by_source.items()):
        if len(rows)<10:raise ValueError(f'Not enough {source}/{label} for development split')
        if source=='air':
            # Later writing attempts are held out as contiguous blocks per class.
            rows.sort(key=lambda r:(r['created_at_utc'],r['id']))
            ntrain=int(len(rows)*.6)
            nval=int(len(rows)*.2)
        else:
            rows.sort(key=lambda r:r['id'])
            rng.shuffle(rows)
            ntrain=int(len(rows)*.8)
            nval=int(len(rows)*.1)
        for index,row in enumerate(rows):
            role='train' if index<ntrain else 'val' if index<ntrain+nval else 'test'
            row['split']=role
            splits[role].append(row)
    observed={}
    seen_ids=set()
    for role,rows in splits.items():
        for row in rows:
            if row['id'] in seen_ids:raise ValueError('Repeated sample ID')
            seen_ids.add(row['id'])
            previous=observed.setdefault(row['sha256'],role)
            if previous!=role:raise ValueError('Identical image appears in multiple splits')
        if {r['label'] for r in rows}!=set(CLASSES):raise ValueError(f'{role} is missing a class')
    stats={role:{'total':len(rows),'classes':dict(Counter(r['label'] for r in rows)),
                 'source_classes':dict(Counter(f"{r['source']}/{r['label']}" for r in rows))}
           for role,rows in splits.items()}
    report={'schema_version':1,'seed':seed,'scope':'same-session-development',
            'raw_samples':sum(len(v) for v in by_source.values()),'splits':stats,
            'air_groups':sorted({r['writer']+'/'+r['session'] for r in splits['train'] if r['source']=='air'}),
            'limitations':['Air samples come from one metadata writer/session; no claim about a new person or new session.',
                           'UNKNOWN validation/test is public Kaggle only; real air-writing UNKNOWN rejection is unmeasured.',
                           'Public validation/test supports development; source labels/styles can differ from the camera domain.'],
            'leakage_checks':{'same_id_across_splits':False,'same_png_hash_across_splits':False},
            'air_policy':'first 60% train, next 20% validation, last 20% test per class by capture time',
            'public_policy':'80/10/10 stratified by output class, seed fixed',
            'source_dataset_modified':False}
    output.mkdir(parents=True,exist_ok=True)
    for role,rows in splits.items():
        rows.sort(key=lambda r:(r['source'],r['label'],r['id']))
        (output/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    (output/'split_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',default='data/raw')
    p.add_argument('--public',default='data/public/kaggle_az')
    p.add_argument('--output',default='data/development_splits')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    print(json.dumps(prepare_development_split(a.raw,a.public,a.output,a.seed),indent=2))


if __name__=='__main__':main()
