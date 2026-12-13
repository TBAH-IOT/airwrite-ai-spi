"""Fine-tune a frozen-backbone head for approved S/G handwriting + sparse positives.

Candidate only. Uses original train/val ancestry, never the original test for
selection. The two user-approved personal examples are TRAIN, not a test claim.
"""
import argparse
import copy
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np

from airwrite.calibrate import operating_metrics,source_operating_metrics
from airwrite.data import CLASSES,read_manifest
from airwrite.images import RENDER_VERSION
from airwrite.model import build_model,model_hash
from airwrite.personalization_data import APPROVED_EXAMPLES,prepare_personalization
from airwrite.train_engine import cache_features,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--output',default='models/experiments/personalized_head_trial')
    args=parser.parse_args()
    import cv2
    import torch
    from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
    torch.set_num_threads(2);cv2.setNumThreads(1)
    random.seed(20261213);np.random.seed(20261213);torch.manual_seed(20261213)
    reportdir=Path('reports/experiments/personalized_head_trial');reportdir.mkdir(parents=True,exist_ok=True)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    def progress(fields):write_json(reportdir/'progress.json',{'elapsed_seconds':time.perf_counter()-started,**fields})
    root=Path('data/experiments/personalized_v3')
    preparation=prepare_personalization('data/development_splits/train.jsonl',
        'data/development_splits/val.jsonl',root,'data/live_eval',APPROVED_EXAMPLES)
    train=read_manifest('data/development_splits/train.jsonl');val=read_manifest('data/development_splits/val.jsonl')
    negative=read_manifest('data/experiments/unknown_exposure/train.jsonl')
    neg_val=read_manifest('data/experiments/unknown_exposure/val.jsonl')
    positive=read_manifest(root/'train.jsonl');pos_val=read_manifest(root/'val.jsonl')
    assert not ({r['sha256'] for r in train+negative+positive}&{r['sha256'] for r in val+neg_val+pos_val})
    assert not (set(APPROVED_EXAMPLES)&{r.get('parent_id') for r in pos_val})
    parent=Path('models/experiments/unknown_exposure/classifier.pt');parent_hash=model_hash(parent)
    state=torch.load(parent,weights_only=True,map_location='cpu')
    model=build_model();model.load_state_dict(state['state_dict']);model.eval()
    cache=Path(args.cache_dir)
    # Existing feature caches originate from the baseline. Check exact frozen
    # backbone equality before reusing them; fall back to recomputation otherwise.
    baseline=Path('models/classifier.pt')
    reuse=False
    if baseline.is_file():
        old=torch.load(baseline,weights_only=True,map_location='cpu')
        reuse=all(torch.equal(v,old['state_dict']['features.'+k]) for k,v in model.features.state_dict().items())
        reuse=reuse and state.get('parent_checkpoint_sha256')==model_hash(baseline)
    def cached(rows,variants,name,legacy=None):
        target=cache/name
        source=cache/legacy if legacy else target
        if reuse and source.is_file():
            values=torch.load(source,weights_only=True)
            assert values['labels'].tolist()==[CLASSES.index(r['label']) for r in rows]*variants
            return values['features'],values['labels'],rows*variants
        return cache_features(model,rows,variants,32,'cpu',target,progress)
    tx,ty,tr=cached(train,2,'personal_base_train.pt','train_features.pt')
    nx,ny,nr=cached(negative,2,'personal_negative_train.pt','unknown_train.pt')
    vx,vy,vr=cached(val,1,'personal_base_val.pt','val_features.pt')
    nvx,nvy,nvr=cached(neg_val,1,'personal_negative_val.pt','unknown_val.pt')
    px,py,pr=cached(positive,1,'personal_known_train.pt')
    pvx,pvy,pvr=cached(pos_val,1,'personal_known_val.pt')
    x=torch.cat([tx,nx,px]);y=torch.cat([ty,ny,py]);rows=tr+nr+pr
    val_x=torch.cat([vx,nvx,pvx]);val_y=torch.cat([vy,nvy,pvy]);validation=vr+nvr+pvr
    def group(row):
        if row['label']=='UNKNOWN':
            suffix='public' if row['source']=='kaggle' else 'stroke' if row.get('kind')=='public_stroke_style' else 'trajectory'
        elif row['source']=='air':suffix='air'
        elif row['source']=='kaggle':suffix='public'
        elif row.get('user_approved'):suffix='personal'
        else:suffix=row['kind']
        return row['label']+'/'+suffix
    counts=Counter(group(r) for r in rows)
    masses={}
    for label in CLASSES[:4]:
        personal=label in APPROVED_EXAMPLES.values()
        for source,mass in [('air',.4 if personal else .5),('air_sparse',.2),
                            ('public',.15),('public_stroke_known',.15)]:masses[label+'/'+source]=.2*mass
        if personal:masses[label+'/personal']=.2*.1
    masses.update({'UNKNOWN/public':.04,'UNKNOWN/stroke':.08,'UNKNOWN/trajectory':.08})
    assert abs(sum(masses.values())-1)<1e-8
    weights=[masses[group(r)]/counts[group(r)] for r in rows]
    sampler=WeightedRandomSampler(weights,6000,replacement=True,generator=torch.Generator().manual_seed(1226))
    # Personalize only the final S/G output rows. Hidden representation and
    # R/T/UNKNOWN output rows remain exactly equal to the approved parent.
    with torch.inference_mode():
        hidden=torch.cat([model.classifier[1](model.classifier[0](b)) for b in x.split(256)])
        val_hidden=torch.cat([model.classifier[1](model.classifier[0](b)) for b in val_x.split(256)])
        teacher_logits=model.classifier[-1](hidden).clone()
    hidden=hidden.clone();val_hidden=val_hidden.clone();teacher_logits=teacher_logits.clone()
    personal_mask=torch.tensor([r.get('user_approved',False) for r in rows],dtype=torch.bool)
    loader=DataLoader(TensorDataset(hidden,y,teacher_logits,personal_mask),batch_size=256,sampler=sampler)
    final=model.classifier[-1]
    parent_final=copy.deepcopy(final.state_dict())
    optimizer=torch.optim.AdamW(final.parameters(),lr=.002,weight_decay=0)
    threshold,margin=.95,.90
    history=[];best=-1.;best_state=None;stale=0
    personal_indices=[i for i,r in enumerate(rows) if r.get('kind')=='personal_original']
    assert len(personal_indices)==2
    def detail(probs):
        samples=[]
        for row,p in zip(validation,probs):
            source='air' if row['source']=='air' or row.get('kind')=='air_sparse' else 'kaggle' if row['source']=='kaggle' or row.get('kind')=='public_stroke_known' else row['source']
            samples.append({'id':row['id'],'label':row['label'],'source':source,'probabilities':p})
        return samples,source_operating_metrics(samples,threshold,margin)
    for epoch in range(1,101):
        loss_sum=0.
        for batch,truth,teacher,personal in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=final(batch)
            supervised=torch.nn.functional.cross_entropy(logits,truth)
            retain=~personal
            distill=torch.nn.functional.kl_div(torch.nn.functional.log_softmax(logits[retain]/2,1),
                torch.nn.functional.softmax(teacher[retain]/2,1),reduction='batchmean')*4 if retain.any() else logits.sum()*0
            loss=supervised+.5*distill
            loss.backward()
            final.weight.grad[2:]=0;final.bias.grad[2:]=0
            optimizer.step()
            with torch.no_grad():
                final.weight[2:]=parent_final['weight'][2:];final.bias[2:]=parent_final['bias'][2:]
            loss_sum+=float(loss)*len(truth)
        with torch.inference_mode():
            probs=torch.cat([final(b).softmax(1) for b in val_hidden.split(256)]).tolist()
            personal_probs=final(hidden[personal_indices]).softmax(1).tolist()
        samples,metrics=detail(probs)
        personal_rows=[{'label':rows[i]['label'],'probabilities':p} for i,p in zip(personal_indices,personal_probs)]
        fit=operating_metrics(personal_rows,threshold,margin)
        eligible=(fit['correct_accept']==2 and all(m['unknown_false_accept_rate'] is None or m['unknown_false_accept_rate']<=.01 for m in metrics.values()) and
            all(m['known_wrong_command_rate'] is None or m['known_wrong_command_rate']<=.01 for m in metrics.values()))
        score=.7*metrics['air']['known_accept_rate']+.3*metrics['kaggle']['known_accept_rate']
        item={'epoch':epoch,'loss':loss_sum/6000,'score':score,'eligible':eligible,
              'personal_train_correct_accept':fit['correct_accept'],'metrics':metrics}
        history.append(item);print(json.dumps(item),flush=True)
        if eligible and score>best+1e-6:
            best=score;best_state=copy.deepcopy(model.classifier.state_dict());best_probs=probs;best_epoch=epoch;stale=0
        elif best_state is not None:stale+=1
        progress({'phase':'head','epoch':epoch,'history':history,'best_epoch':best_epoch if best_state is not None else None})
        if stale>=12:break
    if best_state is None:raise RuntimeError('No candidate meets fixed-threshold validation constraints')
    model.classifier.load_state_dict(best_state)
    assert torch.equal(model.classifier[-1].weight[2:],parent_final['weight'][2:])
    assert torch.equal(model.classifier[-1].bias[2:],parent_final['bias'][2:])
    checkpoint=out/'classifier.pt'
    torch.save({'state_dict':model.state_dict(),'classes':CLASSES,'render_version':RENDER_VERSION,
        'phase':'head','smoke_test':False,'parent_checkpoint_sha256':parent_hash,'best_epoch':best_epoch,
        'training_scope':['sparse-known-augmentation','explicit-user-personalization-S-G','S-G-output-rows-only'],
        'contains_synthetic_unknown':True,'real_air_unknown_training_samples':0,
        'explicit_personal_training_examples':dict(APPROVED_EXAMPLES),'new_real_personal_samples':2,
        'frozen_hidden_and_R_T_UNKNOWN_rows':True},checkpoint)
    samples,metrics=detail(best_probs)
    calibration={'checkpoint_sha256':model_hash(checkpoint),'threshold':threshold,'margin':margin,
        'deployment_confirmed':False,'scope':['personalized-development','synthetic-unknown-validation'],
        'air_unknown_validation_samples':0,'validation_metrics':operating_metrics(samples,threshold,margin),
        'validation_metrics_by_source':metrics,'policy':'Threshold 0.95 and margin 0.90 unchanged from v2; candidate chosen on held-out original/derived validation.',
        'personal_training_samples':2,'personal_samples_used_for_validation':False,
        'frozen_hidden_and_R_T_UNKNOWN_rows':True}
    write_json(out/'calibration.json',calibration)
    write_json(reportdir/'training_report.json',{'preparation':preparation,'best_epoch':best_epoch,
        'history':history,'expected_group_mass':masses,'real_personal_samples':2,
        'validation_samples':samples,'parent_checkpoint_sha256':parent_hash,'checkpoint_sha256':model_hash(checkpoint),
        'personal_samples_are_training_not_test':True,'unapproved_live_used':False,
        'original_test_used_for_selection':False,'threshold_lowered':False,'elapsed_seconds':time.perf_counter()-started})
    assert model_hash(parent)==parent_hash
    progress({'status':'complete','best_epoch':best_epoch,'checkpoint':str(checkpoint)})
    print(json.dumps({'done':True,'best_epoch':best_epoch,'calibration':calibration}),flush=True)


if __name__=='__main__':main()
