"""Candidate head training. Existing weights, raw data and live-eval stay untouched."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
from airwrite.data import CLASSES,read_manifest
from airwrite.model import build_model,model_hash
from airwrite.images import RENDER_VERSION
from airwrite.train_engine import cache_features,write_json
from airwrite.unknown_data import prepare_unknown_exposure
from airwrite.calibrate import select_operating_point,operating_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache-dir',required=True)
    p.add_argument('--output',default='models/experiments/unknown_exposure')
    a=p.parse_args()
    import torch
    from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
    torch.set_num_threads(2);random.seed(42);np.random.seed(42);torch.manual_seed(42)
    import cv2
    cv2.setNumThreads(1)
    started=time.perf_counter();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    reportdir=Path('reports/experiments/unknown_exposure');reportdir.mkdir(parents=True,exist_ok=True)
    base_hash=model_hash('models/classifier.pt')
    def progress(fields):write_json(reportdir/'progress.json',{'elapsed_seconds':time.perf_counter()-started,**fields})
    derived_root=Path('data/experiments/unknown_exposure')
    preparation=prepare_unknown_exposure('data/development_splits/train.jsonl','data/development_splits/val.jsonl',derived_root)
    train=read_manifest('data/development_splits/train.jsonl');val=read_manifest('data/development_splits/val.jsonl')
    extra=read_manifest(derived_root/'train.jsonl');extra_val=read_manifest(derived_root/'val.jsonl')
    assert not ({r['sha256'] for r in train+extra}&{r['sha256'] for r in val+extra_val})
    model=build_model();base=torch.load('models/classifier.pt',weights_only=True,map_location='cpu')
    assert base['phase']=='head'
    model.load_state_dict(base['state_dict']);model.eval()
    cached=torch.load(Path(a.cache_dir)/'train_features.pt',weights_only=True)
    held=torch.load(Path(a.cache_dir)/'val_features.pt',weights_only=True)
    assert cached['labels'].tolist()==[CLASSES.index(r['label']) for r in train]*2
    extra_x,extra_y,extra_rows=cache_features(model,extra,2,32,'cpu',Path(a.cache_dir)/'unknown_train.pt',progress)
    val_x,val_y,_=cache_features(model,extra_val,1,32,'cpu',Path(a.cache_dir)/'unknown_val.pt',progress)
    features=torch.cat([cached['features'],extra_x]);labels=torch.cat([cached['labels'],extra_y])
    rows=train*2+extra_rows;validation=val+extra_val
    vx=torch.cat([held['features'],val_x]);vy=torch.cat([held['labels'],val_y])
    def group(row):
        if row['label']!='UNKNOWN':return row['label']+'/'+row['source']
        if row['source']=='kaggle':return 'UNKNOWN/public'
        return 'UNKNOWN/'+('stroke' if row['kind']=='public_stroke_style' else 'trajectory')
    counts=Counter(group(r) for r in rows)
    masses={f'{c}/{s}':.2*(.7 if s=='air' else .3) for c in CLASSES[:4] for s in ('air','kaggle')}
    masses.update({'UNKNOWN/public':.2*.2,'UNKNOWN/stroke':.2*.4,'UNKNOWN/trajectory':.2*.4})
    weights=[masses[group(r)]/counts[group(r)] for r in rows]
    sampler=WeightedRandomSampler(weights,6000,replacement=True,generator=torch.Generator().manual_seed(43))
    loader=DataLoader(TensorDataset(features,labels),batch_size=256,sampler=sampler)
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.0007,weight_decay=.0001)
    best=-1;best_state=None;best_probs=None;history=[];stale=0
    for epoch in range(1,31):
        model.classifier.train();loss_sum=0
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(model.classifier(x),y)
            loss.backward();optimizer.step();loss_sum+=float(loss)*len(y)
        model.classifier.eval()
        with torch.inference_mode():probs=torch.cat([model.classifier(x).softmax(1) for x in vx.split(256)]).tolist()
        pred=np.argmax(probs,axis=1);truth=vy.numpy()
        air=[i for i,r in enumerate(validation) if r['source']=='air']
        public=[i for i,r in enumerate(validation) if r['source']=='kaggle']
        negatives=list(range(len(val),len(validation)))
        air_acc=float(np.mean(pred[air]==truth[air]));public_acc=float(np.mean(pred[public]==truth[public]))
        negative_acc=float(np.mean(pred[negatives]==4))
        score=.55*air_acc+.15*public_acc+.30*negative_acc
        history.append({'epoch':epoch,'loss':loss_sum/6000,'air_accuracy':air_acc,'public_accuracy':public_acc,
                        'derived_unknown_recall':negative_acc,'selection_score':score})
        print(json.dumps(history[-1]),flush=True)
        if score>best+1e-6:
            best=score;best_state=copy.deepcopy(model.classifier.state_dict());best_probs=probs;best_epoch=epoch;stale=0
        else:stale+=1
        progress({'phase':'head','epoch':epoch,'history':history,'best_epoch':best_epoch})
        if stale>=6:break
    model.classifier.load_state_dict(best_state)
    checkpoint=out/'classifier.pt'
    torch.save({'state_dict':model.state_dict(),'classes':CLASSES,'render_version':RENDER_VERSION,
        'phase':'head','smoke_test':False,'contains_synthetic_unknown':True,
        'parent_checkpoint_sha256':base_hash,'best_epoch':best_epoch,
        'training_scope':['synthetic-unknown-exposure','same-session-development'],
        'real_air_unknown_training_samples':0},checkpoint)
    samples=[{'id':r['id'],'label':r['label'],'source':r['source'],'probabilities':p} for r,p in zip(validation,best_probs)]
    operating=select_operating_point(samples,.01,.01,per_source_unknown=True)
    write_json(out/'calibration.json',{'checkpoint_sha256':model_hash(checkpoint),'threshold':operating['threshold'],
        'margin':operating['margin'],'deployment_confirmed':False,'scope':['synthetic-unknown-validation'],
        'air_unknown_validation_samples':0,'validation_metrics':operating['overall'],
        'validation_metrics_by_source':operating['by_source']})
    assert model_hash('models/classifier.pt')==base_hash
    report={'preparation':preparation,'best_epoch':best_epoch,'history':history,'operating':operating,
            'expected_group_mass':masses,'model':str(checkpoint),'parent_model_unchanged':True,
            'live_eval_used_for_training_or_calibration':False,'test_used_for_selection':False,
            'validation_samples':samples,'elapsed_seconds':time.perf_counter()-started,
            'limitations':['No real air UNKNOWN training/validation. Synthetic negatives are a development approximation.',
                'Camera positives still come from one original person/session. New-session evaluation remains required.']}
    write_json(reportdir/'training_report.json',report);progress({'status':'complete','best_epoch':best_epoch})
    print(json.dumps({'done':True,'best_epoch':best_epoch,'operating':operating,'elapsed_seconds':time.perf_counter()-started}),flush=True)


if __name__=='__main__':main()
