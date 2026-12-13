"""Known-letter coverage and explicitly approved personal examples.

Live-eval is never swept for training. Only the IDs explicitly labelled by
the user are copied to a separate development dataset; evaluation files remain
unchanged. Their augmentations are training data, never independent validation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .data import CLASSES,read_manifest
from .images import render
from .unknown_data import stroke_style


APPROVED_EXAMPLES={
    '876995cb-1b61-47f1-a780-aebea8d6b727':'S',
    '08267c88-0bcb-477c-ac3e-ad94bda13cd4':'G',
    'c63a45e0-76f2-46bc-9586-d253193e0136':'G',
    '0637f367-3a35-423c-ab0b-0d588d8cf3fe':'S',
    '8465e9be-f3e3-47f2-a172-a338183ba605':'S',
    '98038808-17eb-48f1-bfa5-1649b4b8015f':'G',
    'ee71418c-faa5-4eff-91b7-0341413b9125':'G',
    '36b981ad-3175-4ad6-9106-80de48112ab7':'G',
    '951d72e3-64ad-42ef-8660-f1d136b9c0f5':'G',
    '92a41c6c-8449-4457-a63b-6d7d97c54aba':'G',
    '5549fd8a-dec8-4d53-bf1f-73ccd2388262':'S',
    '8b943e54-1f16-4538-b192-a505a5156a73':'S',
    '5a1a5dce-1489-4351-ac59-9da6ecb815ad':'S',
    '17b739ef-c496-4be5-8e4e-bea4267efb9a':'S',
    '4f97f2e9-348f-42d3-bafd-e2edef10c40f':'G',
    '81bb2b0c-2656-4481-8af4-bd523000e0a1':'G',
    'b0bac4f1-446a-44e5-9149-910958ed9bf4':'G',
    'e4c0aace-0492-4939-9271-7397186cbd56':'G',
    '58e513dc-23b3-4c34-80a2-28128000c935':'S',
    'e92108f7-fabf-41d4-a199-0e7b548fd5af':'S',
    '58c188ab-fe06-4cfe-a5a6-fa04426c2bf4':'G',
    '0748081d-1014-4b92-99f6-8e216baa0b47':'G',
}


def sparse_variant(strokes,rng,count=None):
    """Keep all strokes/endpoints, vary point density and mild geometry; no flips."""
    strokes=[np.asarray(s,dtype=float) for s in strokes if s]
    if not strokes:raise ValueError('Empty trajectory')
    if any(s.ndim!=2 or s.shape[1]!=2 or not np.isfinite(s).all() for s in strokes):
        raise ValueError('Invalid trajectory')
    points=np.concatenate(strokes)
    extent=max(float(np.ptp(points,axis=0).max()),1e-6)
    center=(points.max(0)+points.min(0))/2
    angle=rng.uniform(-.16,.16)
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    affine=np.array([[rng.uniform(.85,1.17),rng.uniform(-.09,.09)],[0,rng.uniform(.85,1.17)]])@rot
    target=int(rng.integers(12,21)) if count is None else int(count)
    result=[]
    for stroke in strokes:
        n=min(len(stroke),max(2,round(target*len(stroke)/len(points))))
        indices=np.unique(np.linspace(0,len(stroke)-1,n).round().astype(int))
        p=(stroke[indices]-center)@affine.T
        p+=rng.normal(0,.002*extent,p.shape)
        result.append((p+center).tolist())
    return result


def prepare_spiral_negatives(output,train_count=240,val_count=60,seed=20261214):
    """Separate synthetic train/val spirals, not camera data or stress fixtures."""
    output=Path(output)
    if 'live_eval' in output.parts:raise ValueError('Do not write synthetic training data into evaluation')
    seen=set();report={}
    for offset,(role,count) in enumerate((('train',train_count),('val',val_count))):
        rng=np.random.default_rng(seed+offset);folder=output/role;folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        for _ in range(count):
            n=int(rng.integers(45,150));turns=rng.uniform(1.5,3.5)
            t=np.linspace(0,turns*2*np.pi,n)*rng.choice([-1,1])+rng.uniform(-np.pi,np.pi)
            radius=np.linspace(rng.uniform(.015,.06),.4,n)**rng.uniform(.8,1.2)
            points=np.column_stack([radius*np.cos(t)*rng.uniform(.7,1.3),radius*np.sin(t)*rng.uniform(.7,1.3)])
            points+=rng.normal(0,.003,points.shape)
            image=render([points.tolist()]);raster=hashlib.sha256(image.tobytes()).hexdigest()
            if raster in seen:continue
            seen.add(raster);path=folder/f'{raster}.png';image.save(path)
            rows.append({'id':f'personal-spiral-{raster}','label':'UNKNOWN','split':role,
                'source':'synthetic_hard_unknown','kind':'spiral','synthetic':True,
                'path':os.path.relpath(path,output).replace('\\','/'),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        (output/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        report[role]=len(rows)
    report.update(seed=seed,camera_samples=False,stress_fixture_seed_used=False,
                  note='Spiral is now an explicitly trained synthetic family; later spiral checks are regressions, not unseen-family evidence.')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def prepare_closed_negatives(output,train_count=320,val_count=100,seed=202612150):
    """Closed polygons/contours from independent seeds, never diagnostic fixtures.

    This broad family is negative training after a closed-shape diagnostic
    exposed a coverage gap. Later polygon diagnostics are regression evidence.
    """
    output=Path(output)
    if 'live_eval' in output.parts:raise ValueError('Do not write training into evaluation')
    seen=set();report={}
    for offset,(role,count) in enumerate((('train',train_count),('val',val_count))):
        rng=np.random.default_rng(seed+offset);folder=output/role;folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        while len(rows)<count:
            n=int(rng.integers(3,10))
            angles=np.arange(n)*2*np.pi/n+rng.uniform(-np.pi,np.pi)
            angles+=rng.uniform(-.12,.12,n)
            radius=rng.uniform(.28,.42,n)
            points=np.column_stack([radius*np.cos(angles)*rng.uniform(.7,1.3),
                                    radius*np.sin(angles)*rng.uniform(.7,1.3)])
            # Exact closure; no near-open C/G shapes are mislabeled UNKNOWN.
            points=np.concatenate([points,points[:1]])
            image=render([points.tolist()]);raster=hashlib.sha256(image.tobytes()).hexdigest()
            if raster in seen:continue
            seen.add(raster);path=folder/f'{raster}.png';image.save(path)
            rows.append({'id':f'closed-negative-{raster}','label':'UNKNOWN','split':role,
                'source':'synthetic_closed_unknown','kind':'closed_polygon','synthetic':True,
                'path':os.path.relpath(path,output).replace('\\','/'),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        (output/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        report[role]=len(rows)
    report.update(seed=seed,camera_samples=False,diagnostic_fixtures_used=False,
        note='Closed polygons are trained after a diagnostic failure. Later polygon checks are regression evidence, not an unseen-family estimate.')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def prepare_personalization(train_manifest,val_manifest,output,live_directory,
                            approved_examples,train_variants=4,val_variants=2,
                            public_train_per_class=100,public_val_per_class=20,personal_variants=32):
    output=Path(output)
    if 'live_eval' in output.parts:raise ValueError('Do not write adaptation into evaluation')
    if dict(approved_examples)!=APPROVED_EXAMPLES:
        raise ValueError('This adaptation requires the exact user-approved S/G examples')
    parents={role:read_manifest(path) for role,path in [('train',train_manifest),('val',val_manifest)]}
    for role,rows in parents.items():
        if any(r['split']!=role or r.get('training_eligible') is False or
               'live_eval' in Path(r['resolved_path']).parts for r in rows):
            raise ValueError('Wrong split or unapproved live-eval input')
    if {r['id'] for r in parents['train']}&{r['id'] for r in parents['val']}:
        raise ValueError('Parent split leakage')
    approved=[]
    for sample_id,label in approved_examples.items():
        path=Path(live_directory)/f'{sample_id}.json'
        meta=json.loads(path.read_text(encoding='utf-8'))
        if meta['id']!=sample_id or meta['source']!='camera_live_evaluation':
            raise ValueError('Unexpected approved example source')
        approved.append((sample_id,label,meta,path.with_suffix('.png')))
    seen=set();report={}
    for role,source_rows in parents.items():
        rng=np.random.default_rng(20261213+(0 if role=='train' else 1000))
        folder=output/role;folder.mkdir(parents=True,exist_ok=True)
        rows=[]
        def save(image,label,kind,parent_id,parent_split,approval=None):
            raster=hashlib.sha256(image.tobytes()).hexdigest()
            if raster in seen:return
            seen.add(raster)
            path=folder/f'{raster}.png';image.save(path)
            row={'id':f'personal-v3-{raster}','label':label,'split':role,'source':'derived_known',
                'kind':kind,'synthetic':kind!='personal_original',
                'path':os.path.relpath(path,output).replace('\\','/'),
                'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                'parent_id':parent_id,'parent_split':parent_split,'user_approved':approval is not None,
                'approval':approval,'training_eligible':True}
            rows.append(row)
        variants=train_variants if role=='train' else val_variants
        for row in source_rows:
            if row['source']=='air' and row['label'] in CLASSES[:4]:
                meta=json.loads(Path(row['resolved_path']).with_suffix('.json').read_text(encoding='utf-8'))
                for _ in range(variants):
                    save(render(sparse_variant(meta['strokes'],rng)),row['label'],'air_sparse',row['id'],role)
        quota=public_train_per_class if role=='train' else public_val_per_class
        for label in CLASSES[:4]:
            pool=[r for r in source_rows if r['source']=='kaggle' and r['label']==label]
            for index in rng.permutation(len(pool))[:quota]:
                row=pool[int(index)]
                with Image.open(row['resolved_path']) as image:
                    save(stroke_style(image),label,'public_stroke_known',row['id'],role)
        if role=='train':
            for sample_id,label,meta,png in approved:
                consent={'date':'2026-12-13','source':'explicit user request to learn these S/G handwriting examples',
                    'original_png_sha256':hashlib.sha256(png.read_bytes()).hexdigest(),
                    'independent_evaluation_eligible':False}
                with Image.open(png) as image:
                    save(image.convert('L'),label,'personal_original',sample_id,'approved-personal-train',consent)
                for _ in range(personal_variants-1):
                    save(render(sparse_variant(meta['strokes'],rng,count=rng.integers(12,25))),label,
                        'personal_augmented',sample_id,'approved-personal-train',consent)
        (output/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
        report[role]={kind:sum(r['kind']==kind for r in rows) for kind in sorted({r['kind'] for r in rows})}
    report.update(real_user_approved_samples=len(approved),approved_examples=approved_examples,
        live_evaluation_files_modified=False,unapproved_live_samples_used=False,
        personal_examples_used_for_validation=False,test_used_for_selection=False,
        note='Synthetic variants are not independent people or samples; fresh writing is still required.')
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
