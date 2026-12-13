"""Paired frozen-backbone experiment: same initialization, features and sample budget.

The published checkpoint's selected phase was a frozen-backbone head. This
experiment therefore controls that phase; it does not claim to compare all
possible full-network fine-tuning schedules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

from airwrite.data import CLASSES,read_manifest
from airwrite.images import RENDER_VERSION
from airwrite.model import build_model,model_hash
from airwrite.training import balanced_source_weights,sampling_report
from airwrite.train_engine import prediction_metrics,write_json
from airwrite.calibrate import select_operating_point


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache-dir',required=True)
    p.add_argument('--output',default='reports/experiments/k100_u200')
    p.add_argument('--seeds',nargs='+',type=int,default=[42,7,2026])
    a=p.parse_args()
    import torch
    from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
    torch.set_num_threads(2)
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    full=read_manifest('data/development_splits/train.jsonl')
    small=read_manifest('data/experiments/k100_u200/train.jsonl')
    validation=read_manifest('data/development_splits/val.jsonl')
    small_val=read_manifest('data/experiments/k100_u200/val.jsonl')
    if [(r['id'],r['sha256']) for r in validation]!=[(r['id'],r['sha256']) for r in small_val]:
        raise ValueError('Validation differs between scenarios')
    original_hash=model_hash('models/classifier.pt')
    base_manifest_hash=hashlib.sha256(Path('data/development_splits/train.jsonl').read_bytes()+Path('data/development_splits/val.jsonl').read_bytes()).hexdigest()
    reference=torch.load('models/classifier.pt',map_location='cpu',weights_only=True)
    if reference['phase']!='head' or reference['manifest_sha256']!=base_manifest_hash:
        raise ValueError('Cached-feature reference does not match the published model')
    cached=torch.load(Path(a.cache_dir)/'train_features.pt',weights_only=True)
    heldout=torch.load(Path(a.cache_dir)/'val_features.pt',weights_only=True)
    variants=len(cached['labels'])//len(full)
    if variants!=2 or cached['labels'].tolist()!=[CLASSES.index(r['label']) for r in full]*variants:
        raise ValueError('Cached features are not aligned with the original train manifest')
    if heldout['labels'].tolist()!=[CLASSES.index(r['label']) for r in validation]:
        raise ValueError('Validation cache is not aligned')
    full_index={row['id']:i for i,row in enumerate(full)}
    cases={'full':full,'k100_u200':small}
    results=[];best_small_score=-1;best_small_state=None;best_small_operating=None;best_small_seed=None
    started=time.perf_counter()
    for seed in a.seeds:
        for name,rows in cases.items():
            torch.manual_seed(seed)
            model=build_model(pretrained=True)
            if not all(torch.equal(value,reference['state_dict'][key]) for key,value in model.state_dict().items() if key.startswith('features.')):
                raise ValueError('Reference features are not the unchanged pretrained backbone')
            expanded=rows*variants
            indices=[full_index[row['id']]+variant*len(full) for variant in range(variants) for row in rows]
            features,labels=cached['features'][indices],cached['labels'][indices]
            weights=balanced_source_weights(expanded,.7)
            generator=torch.Generator().manual_seed(seed+1000)
            sampler=WeightedRandomSampler(weights,len(full),replacement=True,generator=generator)
            loader=DataLoader(TensorDataset(features,labels,torch.arange(len(expanded))),batch_size=256,sampler=sampler)
            optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.001,weight_decay=.0001)
            history=[];best=-1;best_state=None;best_probs=None;stale=0;best_epoch=0
            for epoch in range(1,17):
                model.classifier.train();loss_sum=0;draws=0;source_counts=Counter()
                for x,y,row_indices in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss=torch.nn.functional.cross_entropy(model.classifier(x),y)
                    loss.backward();optimizer.step()
                    loss_sum+=float(loss)*len(y);draws+=len(y)
                    source_counts.update(expanded[i]['source'] for i in row_indices.tolist())
                model.classifier.eval();probs=[]
                with torch.inference_mode():
                    for x in heldout['features'].split(256):probs.extend(model.classifier(x).softmax(1).tolist())
                predicted=[max(range(5),key=lambda k:p[k]) for p in probs]
                report=prediction_metrics(validation,heldout['labels'].tolist(),predicted)
                score=report['selection_score']
                history.append({'epoch':epoch,'loss':loss_sum/draws,'validation':report,'drawn_source_counts':dict(source_counts)})
                print(f'{name} seed={seed} epoch={epoch} val_air={report["by_source"]["air"]["accuracy"]:.3f} val_public={report["by_source"]["kaggle"]["accuracy"]:.3f} score={score:.4f}',flush=True)
                if score>best+1e-5:
                    best=score;best_epoch=epoch;best_probs=probs;stale=0
                    best_state={k:v.detach().clone() for k,v in model.classifier.state_dict().items()}
                else:stale+=1
                write_json(root/'progress.json',{'status':'running','scenario':name,'seed':seed,'epoch':epoch,'elapsed_seconds':time.perf_counter()-started})
                if stale>=3:break
            samples=[{'id':r['id'],'label':r['label'],'source':r['source'],'probabilities':p} for r,p in zip(validation,best_probs)]
            operating=select_operating_point(samples,.02,.01)
            selected=history[best_epoch-1]['validation']
            trial={'scenario':name,'seed':seed,'train_unique':len(rows),'draws_per_epoch':len(full),
                   'best_epoch':best_epoch,'best_score':best,'validation':selected,'operating':operating,
                   'sampling':sampling_report(expanded,weights),'history':history}
            results.append(trial)
            write_json(root/f'{name}_seed{seed}.json',trial)
            if name=='k100_u200' and best>best_small_score:
                best_small_score=best;best_small_seed=seed;best_small_operating=operating
                model.classifier.load_state_dict(best_state)
                best_small_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    import numpy as np
    summary={}
    for name in cases:
        trials=[r for r in results if r['scenario']==name]
        summary[name]={}
        measures={
          'selection_score':lambda t:t['best_score'],
          'air_accuracy':lambda t:t['validation']['by_source']['air']['accuracy'],
          'public_macro_f1':lambda t:t['validation']['by_source']['kaggle']['macro_f1_present_classes'],
          'air_correct_acceptance':lambda t:t['operating']['by_source']['air']['known_accept_rate'],
          'public_known_correct_acceptance':lambda t:t['operating']['by_source']['kaggle']['known_accept_rate'],
          'unknown_false_acceptance':lambda t:t['operating']['overall']['unknown_false_accept_rate']}
        for metric,fn in measures.items():
            values=[fn(t) for t in trials]
            summary[name][metric]={'mean':float(np.mean(values)),'std':float(np.std(values)),'values':values}
    candidate=Path('models/experiments/k100_u200/classifier.pt');candidate.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':best_small_state,'classes':CLASSES,'render_version':RENDER_VERSION,
       'smoke_test':False,'phase':'head','seed':best_small_seed,'selection_score':best_small_score,
       'training_scope':['same-session-development','reduced-kaggle-validation-ablation'],
       'camera_share_within_class':.7,'experiment':'k100_u200','air_unknown_training_samples':0},candidate)
    calibration={'checkpoint_sha256':model_hash(candidate),'threshold':best_small_operating['threshold'],
      'margin':best_small_operating['margin'],'deployment_confirmed':False,
      'validation_metrics':best_small_operating['overall'],'validation_metrics_by_source':best_small_operating['by_source'],
      'scope':['same-session-development','validation-only-quota-ablation'],'air_unknown_validation_samples':0}
    write_json(candidate.with_name('calibration.json'),calibration)
    unchanged=model_hash('models/classifier.pt')==original_hash
    assert unchanged,'Published model changed during experiment'
    report={'protocol':'paired frozen-backbone comparison; same initialization per seed, cached augmentation, validation and 4240 draws/epoch',
       'seeds':a.seeds,'summary':summary,'candidate_path':str(candidate),'candidate_seed':best_small_seed,
       'candidate_not_promoted':True,'published_checkpoint_unchanged':unchanged,
       'published_checkpoint_sha256':original_hash,'test_used':False,
       'elapsed_seconds':time.perf_counter()-started,
       'limitations':['Validation is reused for checkpoint and threshold selection; these are development results, not a new test.',
                      'Air has one metadata writer/session and no real air UNKNOWN.',
                      'Only frozen-backbone heads are compared, matching the published checkpoint selected phase.']}
    write_json(root/'comparison.json',report)
    write_json(root/'progress.json',{'status':'complete','elapsed_seconds':report['elapsed_seconds']})
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
