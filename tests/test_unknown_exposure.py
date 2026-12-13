import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from airwrite.calibrate import select_operating_point
from airwrite.data import read_manifest
from airwrite.images import render
from airwrite.unknown_data import prepare_unknown_exposure,stroke_style


def parent_manifest(root,role):
    folder=root/role;folder.mkdir()
    stems=[[[0,0],[.8,0]],[[.4,0],[.4,1 if role=='train' else .8]]]
    rows=[]
    for source,label in [('air','T'),('kaggle','UNKNOWN')]:
        image=render(stems if source=='air' else [[[0,0],[.5,.5],[1,0],[.5,-.5],[0,0]]])
        path=folder/f'{source}.png';image.save(path)
        if source=='air':path.with_suffix('.json').write_text(json.dumps({'strokes':stems}))
        rows.append({'id':f'{role}-{source}','label':label,'source':source,'split':role,
                     'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest=root/f'{role}.jsonl';manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    return manifest


def test_derived_unknown_keeps_lineage_and_originals_and_no_cross_split_duplicates(tmp_path):
    train=parent_manifest(tmp_path,'train');val=parent_manifest(tmp_path,'val')
    before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    output=tmp_path/'derived'
    report=prepare_unknown_exposure(train,val,output,primitive_train=4,primitive_val=2)
    train_rows=read_manifest(output/'train.jsonl');val_rows=read_manifest(output/'val.jsonl')
    assert all(r['synthetic'] and r['label']=='UNKNOWN' and r['source']=='derived_unknown' for r in train_rows+val_rows)
    assert all(r['parent_split'] in ('train',None) for r in train_rows)
    assert all(r['parent_split'] in ('val',None) for r in val_rows)
    assert not {r['sha256'] for r in train_rows}&{r['sha256'] for r in val_rows}
    assert all(p.read_bytes()==payload for p,payload in before.items())
    assert report['live_eval_used_for_training_or_calibration'] is False


def test_live_evaluation_is_rejected_as_a_training_parent(tmp_path):
    train=parent_manifest(tmp_path,'train');val=parent_manifest(tmp_path,'val')
    rows=[json.loads(s) for s in train.read_text().splitlines()]
    rows[0]['training_eligible']=False
    train.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='Live-eval'):
        prepare_unknown_exposure(train,val,tmp_path/'derived',primitive_train=0,primitive_val=0)


def test_stroke_style_preserves_black_background_and_fixed_bright_stroke():
    image=Image.new('L',(224,224))
    pixels=np.asarray(image).copy();pixels[20:200,105:120]=255
    result=np.asarray(stroke_style(Image.fromarray(pixels)))
    assert result.dtype==np.uint8 and result.max()==255 and result[0,0]==0
    assert 5<=np.count_nonzero(result[100])<=9


def test_per_source_constraint_prevents_synthetic_negatives_masking_public_errors():
    samples=[{'label':'S','source':'air','probabilities':[.8,.05,.05,.05,.05]}]
    samples +=[{'label':'UNKNOWN','source':'kaggle','probabilities':[.9,.025,.025,.025,.025]}]
    samples +=[{'label':'UNKNOWN','source':'kaggle','probabilities':[0,0,0,0,1]} for _ in range(9)]
    samples +=[{'label':'UNKNOWN','source':'derived_unknown','probabilities':[0,0,0,0,1]} for _ in range(90)]
    relaxed=select_operating_point(samples,.02,.01)
    assert relaxed['by_source']['kaggle']['unknown_false_accept_rate']==.1
    with pytest.raises(ValueError,match='No useful'):
        select_operating_point(samples,.02,.01,per_source_unknown=True)
