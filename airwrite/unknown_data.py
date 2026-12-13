"""Derived negative exposure with explicit lineage. Never consumes live-eval."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .data import read_manifest
from .images import render


def stroke_style(image):
    import cv2
    gray=np.asarray(image.convert('L'),dtype=np.uint8)
    skeleton=cv2.ximgproc.thinning((gray>96).astype('uint8')*255)
    return Image.fromarray(cv2.dilate(skeleton,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))))


def primitive(rng,kind):
    if kind=='line':
        angle=rng.uniform(0,2*math.pi);a=np.array([math.cos(angle),math.sin(angle)])
        points=np.linspace(-.4,.4,45)[:,None]*a
        points+=rng.normal(0,.002,points.shape)
        return [points.tolist()]
    if kind=='elbow':
        angle=rng.uniform(0,2*math.pi)
        p=np.array([[-.4,0],[.35,0],[.35,rng.uniform(.04,.2)]])
        rotation=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        return [(p@rotation).tolist()]
    if kind=='ellipse':
        t=np.linspace(0,2*math.pi,70)
        return [np.column_stack((np.cos(t)*rng.uniform(.2,.4),np.sin(t)*rng.uniform(.2,.4))).tolist()]
    if kind=='zigzag':
        points=np.array([[-.4,-.3],[.4,-.3],[-.4,.3],[.4,.3]])
        points+=rng.normal(0,.025,points.shape)
        return [points.tolist()]
    if kind=='cross':
        return [[[-.4,0],[.4,0]],[[0,-.4],[0,.4]]]
    raise ValueError('Unknown primitive')


def prepare_unknown_exposure(train_manifest,val_manifest,output,seed=20261210,primitive_train=100,primitive_val=30):
    output=Path(output)
    if 'live_eval' in output.parts:raise ValueError('Do not write training data into live evaluation')
    source={'train':read_manifest(train_manifest),'val':read_manifest(val_manifest)}
    if any(r['split']!=role for role,rows in source.items() for r in rows):raise ValueError('Split mismatch')
    if any(r.get('training_eligible') is False or 'live_eval' in Path(r['resolved_path']).parts
           for rows in source.values() for r in rows):raise ValueError('Live-eval must not enter training or calibration')
    if {r['id'] for r in source['train']}&{r['id'] for r in source['val']}:raise ValueError('Parent leakage')
    rngs={role:np.random.default_rng(seed+i) for i,role in enumerate(source)}
    hashes=set();manifests={};counts={}
    for role,rows in source.items():
        folder=output/role;folder.mkdir(parents=True,exist_ok=True)
        derived=[]
        def save(image,kind,parent=None):
            raster=hashlib.sha256(image.tobytes()).hexdigest()
            if raster in hashes:return
            hashes.add(raster)
            path=folder/f'{raster}.png';image.save(path,format='PNG')
            item={'id':f'unknown-exposure-{raster}','label':'UNKNOWN','split':role,
                  'source':'derived_unknown','synthetic':True,'kind':kind,
                  'path':os.path.relpath(path,output).replace('\\','/'),
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'parent_id':parent['id'] if parent else None,
                  'parent_sha256':parent['sha256'] if parent else None,
                  'parent_split':parent['split'] if parent else None}
            derived.append(item)
        for row in rows:
            if row['source']=='kaggle' and row['label']=='UNKNOWN':
                with Image.open(row['resolved_path']) as img:save(stroke_style(img),'public_stroke_style',row)
            elif row['source']=='air':
                meta=json.loads(Path(row['resolved_path']).with_suffix('.json').read_text(encoding='utf-8'))
                points=meta['strokes']
                # Keep <=35% of the original trajectory, not an almost complete known letter.
                n=sum(map(len,points));count=max(2,int(n*rngs[role].uniform(.15,.35)))
                prefix=[]
                for stroke in points:
                    if not count:break
                    piece=stroke[:count];prefix.append(piece);count-=len(piece)
                save(render(prefix),'incomplete_prefix',row)
        for kind in ('line','elbow','ellipse','zigzag','cross'):
            for _ in range(primitive_train if role=='train' else primitive_val):
                save(render(primitive(rngs[role],kind)),f'primitive_{kind}')
        (output/f'{role}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in derived),encoding='utf-8')
        manifests[role]=derived
        counts[role]={kind:sum(r['kind']==kind for r in derived) for kind in sorted({r['kind'] for r in derived})}
    report={'seed':seed,'counts':counts,'source':'derived_unknown; these are synthetic, NOT real camera negatives',
            'original_data_modified':False,'live_eval_used_for_training_or_calibration':False,
            'original_test_used_for_training_or_calibration':False,
            'cross_split_duplicate_raster':False,'lineage':'public source split and camera parent split retained'}
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report
