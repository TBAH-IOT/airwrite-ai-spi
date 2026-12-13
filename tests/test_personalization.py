import hashlib
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from airwrite.data import read_manifest
from airwrite.images import render
from airwrite.personalization_data import APPROVED_EXAMPLES,prepare_personalization,sparse_variant
from test_unknown_exposure import parent_manifest


def approved_live(root):
    root.mkdir()
    strokes={'S':[[[0,0],[-.5,.2],[.4,.8],[0,1]]],
             'G':[[[.3,0],[-.4,.1],[-.5,.8],[.2,1],[.4,.6],[.1,.6]]]}
    for index,(sample_id,label) in enumerate(APPROVED_EXAMPLES.items()):
        path=root/f'{sample_id}.json'
        points=copy.deepcopy(strokes[label]);points[0][1][0]+=.035*index
        path.write_text(json.dumps({'id':sample_id,'source':'camera_live_evaluation',
            'training_eligible':False,'strokes':points}))
        render(points).save(path.with_suffix('.png'))
    (root/'unapproved.json').write_text('This file must never be read as training data.')


def test_personalization_copies_only_explicit_examples_keeps_evaluation_unchanged_and_split_disjoint(tmp_path):
    train=parent_manifest(tmp_path,'train');val=parent_manifest(tmp_path,'val')
    live=tmp_path/'live_eval';approved_live(live)
    before={p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    output=tmp_path/'adaptation'
    report=prepare_personalization(train,val,output,live,APPROVED_EXAMPLES,
        train_variants=2,val_variants=1,public_train_per_class=0,public_val_per_class=0,personal_variants=3)
    tr=read_manifest(output/'train.jsonl');vr=read_manifest(output/'val.jsonl')
    personal=[r for r in tr if r['user_approved']]
    assert len(personal)==len(APPROVED_EXAMPLES)*3 and {r['parent_id'] for r in personal}==set(APPROVED_EXAMPLES)
    assert sum(r['kind']=='personal_original' for r in personal)==len(APPROVED_EXAMPLES)
    assert all(r['split']=='train' and r['approval']['independent_evaluation_eligible'] is False for r in personal)
    assert not any(r['user_approved'] for r in vr)
    assert not ({r['sha256'] for r in tr}&{r['sha256'] for r in vr})
    assert all(p.read_bytes()==data for p,data in before.items())
    assert report['real_user_approved_samples']==len(APPROVED_EXAMPLES) and not report['personal_examples_used_for_validation']


def test_unapproved_live_or_changed_label_is_blocked(tmp_path):
    with pytest.raises(ValueError,match='exact user-approved'):
        prepare_personalization('missing','missing',tmp_path/'out',tmp_path,{'other':'S'})
    train=parent_manifest(tmp_path,'train');val=parent_manifest(tmp_path,'val')
    rows=[json.loads(s) for s in train.read_text().splitlines()]
    rows[0]['training_eligible']=False
    train.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with pytest.raises(ValueError,match='unapproved live-eval'):
        prepare_personalization(train,val,tmp_path/'out',tmp_path,APPROVED_EXAMPLES)


def test_sparse_positive_keeps_pen_up_and_finite_points():
    source=[[[-1,-.5],[-1,0],[-1,.5]],[[1,-.5],[1,0],[1,.5]]]
    strokes=sparse_variant(source,np.random.default_rng(42))
    assert len(strokes)==2 and all(len(s)>=2 for s in strokes)
    assert all(np.isfinite(np.asarray(s)).all() for s in strokes)
    image=np.asarray(render(strokes))
    assert image[:,112].max()==0
    with pytest.raises(ValueError):sparse_variant([],np.random.default_rng(42))


def test_closed_negative_split_is_reproducible_disjoint_and_separate_from_live(tmp_path):
    from airwrite.personalization_data import prepare_closed_negatives
    first=tmp_path/'closed';second=tmp_path/'repeat'
    prepare_closed_negatives(first,train_count=12,val_count=6)
    prepare_closed_negatives(second,train_count=12,val_count=6)
    train=read_manifest(first/'train.jsonl');val=read_manifest(first/'val.jsonl')
    assert len(train)==12 and len(val)==6
    assert not ({r['sha256'] for r in train}&{r['sha256'] for r in val})
    assert all(r['label']=='UNKNOWN' and r['synthetic'] for r in train+val)
    assert (first/'train.jsonl').read_bytes()==(second/'train.jsonl').read_bytes()
    with pytest.raises(ValueError,match='evaluation'):
        prepare_closed_negatives(tmp_path/'live_eval')
