import json
import hashlib
from collections import defaultdict

import numpy as np
import pytest
from PIL import Image

from airwrite.data import CLASSES,metrics,read_manifest
from airwrite.training import balanced_source_weights,sampling_report,validation_score
from airwrite.development_split import prepare_development_split
from airwrite.calibrate import operating_metrics,source_operating_metrics,select_operating_point


def test_sampler_has_equal_class_mass_and_seventy_thirty_sources():
    rows=[]
    for label in CLASSES:
        rows.extend({'label':label,'source':'kaggle'} for _ in range(800))
        if label!='UNKNOWN':rows.extend({'label':label,'source':'air'} for _ in range(60))
    weights=balanced_source_weights(rows,.7)
    report=sampling_report(rows,weights)
    assert sum(weights)==pytest.approx(1)
    assert all(value==pytest.approx(.2) for value in report['expected_class_probabilities'].values())
    assert report['expected_source_probabilities']['air']==pytest.approx(.56)
    assert report['expected_source_probabilities']['kaggle']==pytest.approx(.44)
    assert report['expected_class_source_probabilities']['S/air']==pytest.approx(.14)
    assert report['expected_class_source_probabilities']['S/kaggle']==pytest.approx(.06)
    assert report['expected_class_source_probabilities']['UNKNOWN/kaggle']==pytest.approx(.2)


def test_absent_unknown_in_air_does_not_artificially_cap_air_macro_f1():
    result=metrics([0,1,2,3],[0,1,2,3])
    assert result['macro_f1_present_classes']==1
    assert result['macro_f1']==.8


def test_checkpoint_selection_prioritizes_camera():
    a={'overall':{'macro_f1_present_classes':.9},'by_source':{
        'air':{'macro_f1_present_classes':1},'kaggle':{'macro_f1_present_classes':.8}}}
    b={'overall':{'macro_f1_present_classes':.95},'by_source':{
        'air':{'macro_f1_present_classes':.8},'kaggle':{'macro_f1_present_classes':1}}}
    assert validation_score(a)>validation_score(b)


def test_unmeasured_air_unknown_rate_is_not_reported_as_zero():
    samples=[{'label':'S','source':'air','probabilities':[.9,.025,.025,.025,.025]}]
    result=source_operating_metrics(samples,.8,.1)
    assert result['air']['unknown']==0
    assert result['air']['unknown_false_accept_rate'] is None


def test_four_class_threshold_can_still_accept_confident_unknown():
    samples=[{'label':'UNKNOWN','probabilities':[.99,.003,.003,.004]}]
    result=operating_metrics(samples,.95,.1,CLASSES[:4])
    assert result['unknown_accept']==1


def test_calibration_respects_each_source_wrong_command_constraint():
    samples=[{'label':'S','source':'air','probabilities':[.99,.002,.002,.002,.004]},
             {'label':'G','source':'air','probabilities':[.7,.1,.05,.05,.1]},
             {'label':'S','source':'kaggle','probabilities':[.99,.002,.002,.002,.004]},
             {'label':'UNKNOWN','source':'kaggle','probabilities':[.1,.1,.1,.1,.6]}]
    selected=select_operating_point(samples)
    assert selected['by_source']['air']['wrong_accept']==0
    assert selected['overall']['unknown_accept']==0


def test_development_split_preserves_finalized_dataset_and_chronological_air_blocks(tmp_path,monkeypatch):
    import airwrite.development_split as module
    monkeypatch.setattr(module,'validate_pair',lambda p:json.loads(p.read_text()))
    raw,public,out=tmp_path/'raw',tmp_path/'public',tmp_path/'split'
    rng=np.random.default_rng(22)
    original={}
    for source,root,labels in [('air',raw,CLASSES[:4]),('kaggle',public,CLASSES)]:
        for label in labels:
            folder=root/label;folder.mkdir(parents=True)
            for i in range(10):
                sample_id=f'{source}-{label}-{i:02d}'
                png=folder/f'{sample_id}.png'
                Image.fromarray(rng.integers(0,256,(28,28),dtype=np.uint8)).save(png)
                digest=hashlib.sha256(png.read_bytes()).hexdigest();original[str(png)]=digest
                row={'id':sample_id,'label':label,'writer':'w1','session':'day1','source':source,
                     'synthetic':False,'sha256':digest,'created_at_utc':f'2026-12-10T10:{i:02d}:00Z'}
                png.with_suffix('.json').write_text(json.dumps(row))
    report=prepare_development_split(raw,public,out)
    assert report['raw_samples']==90
    roles={role:read_manifest(out/f'{role}.jsonl') for role in ('train','val','test')}
    assert [len(roles[s]) for s in ('train','val','test')]==[64,13,13]
    for role,expected in [('train',range(6)),('val',range(6,8)),('test',range(8,10))]:
        own={r['id'] for r in roles[role] if r['source']=='air' and r['label']=='S'}
        assert own=={f'air-S-{i:02d}' for i in expected}
    for path,digest in original.items():assert hashlib.sha256(open(path,'rb').read()).hexdigest()==digest
