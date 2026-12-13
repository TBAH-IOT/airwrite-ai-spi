"""Calibrate on validation only, then replay fixed diagnostic cases and old test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from airwrite.calibrate import operating_metrics,select_operating_point
from airwrite.data import CLASSES,read_manifest,GlyphDataset
from airwrite.model import Classifier,model_hash
from airwrite.train_engine import write_json

torch.set_num_threads(2)
root=Path('reports/experiments/unknown_exposure')
training=json.loads((root/'training_report.json').read_text(encoding='utf-8'))
strict=select_operating_point(training['validation_samples'],.01,.01,per_source_unknown=True)
path=Path('models/experiments/unknown_exposure/calibration.json')
calibration=json.loads(path.read_text(encoding='utf-8'))
calibration.update({'threshold':strict['threshold'],'margin':strict['margin'],
    'validation_metrics':strict['overall'],'validation_metrics_by_source':strict['by_source'],
    'selection_policy':'Conservative operating policy: validation unknown false acceptance <=1% in EACH negative source',
    'development_note':'The policy was tightened during investigation of the user-reported regressions; they are not an independent test.'})
write_json(path,calibration)
training['operating']=strict
training['operating_policy']='1% empirical validation FAR per source; not a real-camera guarantee'
write_json(root/'training_report.json',training)
new=Classifier('models/experiments/unknown_exposure/classifier.pt',path)
old=Classifier('models/classifier.pt','models/calibration.json')
assert all(torch.equal(v,old.model.features.state_dict()[k]) for k,v in new.model.features.state_dict().items())
test=read_manifest('data/development_splits/test.jsonl')
loader=torch.utils.data.DataLoader(GlyphDataset(test,new.transform),batch_size=32)
probabilities={'new':[],'old':[]}
with torch.inference_mode():
    for images,_ in loader:
        features=new.model.avgpool(new.model.features(images)).flatten(1)
        probabilities['new'].extend(new.model.classifier(features).softmax(1).tolist())
        probabilities['old'].extend(old.model.classifier(features).softmax(1).tolist())
metrics={}
for name,classifier in [('new',new),('old',old)]:
    samples=[{**r,'probabilities':p} for r,p in zip(test,probabilities[name])]
    metrics[name]={source:operating_metrics([r for r in samples if r['source']==source],
        classifier.calibration['threshold'],classifier.calibration['margin']) for source in ('air','kaggle')}
    metrics[name]['raw_accuracy']=float(np.mean(np.argmax(probabilities[name],axis=1)==[CLASSES.index(r['label']) for r in test]))

# Exact IDs matched to the six user-supplied screenshots by glyph and quality.
# These images and their labels are DIAGNOSTIC ONLY and are never fit/calibration inputs.
reported={'e1496f03-9815-4b71-8f8a-3573082c123a':'O/Q-like loop',
    '3a11376c-40a5-47c5-a13c-f9eb17377bf3':'Z',
    '2a0e8d0a-5deb-44d7-a48e-95416789a091':'K',
    '83b64700-9da4-4564-bee5-8eb2a2520048':'P',
    '66ebcdfc-c812-499a-800b-9b1295b722c2':'H',
    '18820f37-9e0a-4657-aa8f-f382d861eeaf':'unfinished horizontal stroke'}
diagnostics=[]
for sample_id,description in reported.items():
    with Image.open(Path('data/live_eval')/f'{sample_id}.png') as img:
        predictions={name:classifier.predict(img,include_probabilities=True) for name,classifier in [('new',new),('old',old)]}
    diagnostics.append({'id':sample_id,'description':description,'expected_decision':'UNKNOWN',
        'label_source':'explicit user report plus attached screenshot match','predictions':predictions})
live=[]
for file in sorted(Path('data/live_eval').glob('*.json')):
    row=json.loads(file.read_text(encoding='utf-8'))
    with Image.open(file.with_suffix('.png')) as img:result=new.predict(img)
    live.append({'id':row['id'],'ground_truth':row['ground_truth'],'old_prediction':row['prediction']['models'],
                 'new_prediction':result})
report={'checkpoint_sha256':model_hash('models/experiments/unknown_exposure/classifier.pt'),
    'calibration':calibration,'original_test_diagnostics':metrics,'reported_regressions':diagnostics,
    'reported_unknown_rejected':sum(not r['predictions']['new']['accepted'] for r in diagnostics),
    'reported_unknown_total':len(diagnostics),'unlabelled_live_replay':live,
    'live_data_modified':False,'original_model_sha256':model_hash('models/classifier.pt'),
    'claim_scope':'User-reported regression cases, not a fresh unbiased camera test; old test is same-session development.'}
write_json(root/'evaluation.json',report)
print(json.dumps({'old_test':metrics,'regressions':[{k:v for k,v in r.items() if k!='label_source'} for r in diagnostics],
    'rejected':report['reported_unknown_rejected'],'threshold':calibration['threshold'],'margin':calibration['margin']},ensure_ascii=False,indent=2))
