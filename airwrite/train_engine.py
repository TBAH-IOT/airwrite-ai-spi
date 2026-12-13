"""Engine 2: source-balanced transfer learning and camera-prioritized validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from .data import CLASSES,GlyphDataset,metrics,read_manifest
from .images import RENDER_VERSION
from .model import build_model,transform
from .training import balanced_source_weights,sampling_report,validation_score


def write_json(path,value):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def prediction_metrics(rows,truth,predicted):
    result={'overall':metrics(truth,predicted),'by_source':{}}
    for source in sorted({r['source'] for r in rows}):
        indices=[i for i,r in enumerate(rows) if r['source']==source]
        result['by_source'][source]=metrics([truth[i] for i in indices],[predicted[i] for i in indices])
    result['selection_score']=validation_score(result)
    return result


def cache_features(model,rows,augmentation_variants,batch_size,device,cache_path,progress):
    import torch
    from torch.utils.data import DataLoader
    model.eval()
    features,labels,expanded=[],[],[]
    for variant in range(augmentation_variants):
        loader=DataLoader(GlyphDataset(rows,transform(variant>0)),batch_size=batch_size,shuffle=False,num_workers=0)
        for step,(x,y) in enumerate(loader):
            with torch.inference_mode():
                values=model.avgpool(model.features(x.to(device))).flatten(1).cpu()
            features.append(values)
            labels.append(y)
            if step%40==0 or step+1==len(loader):
                print(f'cache variant={variant+1}/{augmentation_variants} batch={step+1}/{len(loader)}',flush=True)
                progress({'phase':'cache','variant':variant+1,'variants':augmentation_variants,'batch':step+1,'batches':len(loader)})
        expanded.extend(rows)
    feature_tensor,label_tensor=torch.cat(features),torch.cat(labels)
    Path(cache_path).parent.mkdir(parents=True,exist_ok=True)
    torch.save({'features':feature_tensor,'labels':label_tensor},cache_path)
    return feature_tensor,label_tensor,expanded


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='config/training.json')
    p.add_argument('--cache-dir',default='work/training_cache')
    a=p.parse_args()
    import torch
    from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
    c=json.loads(Path(a.config).read_text(encoding='utf-8'))
    torch.set_num_threads(c['threads'])
    random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    if c['classes']!=CLASSES:raise ValueError('Class order mismatch')
    device=c['device']
    train_rows,val_rows=read_manifest(c['train_manifest']),read_manifest(c['val_manifest'])
    if any(r['split']!='train' for r in train_rows) or any(r['split']!='val' for r in val_rows):
        raise ValueError('Use train and validation manifests; test is not used in training')
    if {r['sha256'] for r in train_rows}&{r['sha256'] for r in val_rows}:
        raise ValueError('Image leakage between train and validation')
    weights=balanced_source_weights(train_rows,c['camera_share_within_class'])
    report_dir=Path(c['report_dir']);report_dir.mkdir(parents=True,exist_ok=True)
    output=Path(c['output']);output.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    history=[]
    dataset_hash=hashlib.sha256(Path(c['train_manifest']).read_bytes()+Path(c['val_manifest']).read_bytes()).hexdigest()
    details={'config':c,'sampling':sampling_report(train_rows,weights),
             'training_samples':len(train_rows),'validation_samples':len(val_rows),
             'manifest_sha256':dataset_hash,'scope':sorted({r.get('evaluation_scope','unspecified') for r in train_rows}),
             'air_unknown_training_samples':sum(r['source']=='air' and r['label']=='UNKNOWN' for r in train_rows),
             'pretrained':'MobileNet_V3_Small_Weights.IMAGENET1K_V1' if c['pretrained'] else None,
             'parameters':None,'history':history,'test_used_for_selection':False}
    write_json(report_dir/'sampling_report.json',details['sampling'])

    def progress(fields):
        write_json(report_dir/'progress.json',{'status':'running','elapsed_seconds':time.perf_counter()-started,
            'updated_at_utc':datetime.now(timezone.utc).isoformat(),**fields})

    model=build_model(pretrained=c['pretrained']).to(device)
    details['parameters']=sum(param.numel() for param in model.parameters())
    best=-1.0
    best_epoch=0
    global_epoch=0

    def save_best(score,phase,epoch):
        nonlocal best,best_epoch
        if score<=best+1e-5:return False
        best,best_epoch=score,global_epoch
        checkpoint={'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()},
            'classes':CLASSES,'render_version':RENDER_VERSION,'smoke_test':False,'seed':c['seed'],
            'training_scope':details['scope'],'manifest_sha256':dataset_hash,
            'selection_score':score,'best_epoch':global_epoch,'phase':phase,
            'camera_share_within_class':c['camera_share_within_class'],
            'air_unknown_training_samples':details['air_unknown_training_samples']}
        temp=output.with_suffix('.tmp')
        torch.save(checkpoint,temp);os.replace(temp,output)
        return True

    def cached_evaluation(features,truth):
        model.classifier.eval()
        predictions=[]
        with torch.inference_mode():
            for x in features.split(c['head_batch_size']):
                predictions.extend(model.classifier(x.to(device)).argmax(1).cpu().tolist())
        return prediction_metrics(val_rows,truth.tolist(),predictions)

    def record(phase,epoch,loss,validation,source_counts,elapsed):
        item={'epoch':global_epoch,'phase':phase,'phase_epoch':epoch,'training_loss':loss,
              'validation':validation,'drawn_source_counts':dict(source_counts),'duration_seconds':elapsed}
        history.append(item)
        improved=save_best(validation['selection_score'],phase,epoch)
        details.update({'best_score':best,'best_epoch':best_epoch,'history':history,'elapsed_seconds':time.perf_counter()-started})
        write_json(report_dir/'training_report.json',details)
        write_json(output.with_suffix('.training.json'),history)
        air=validation['by_source'].get('air',{}).get('accuracy',0)
        public=validation['by_source'].get('kaggle',{}).get('accuracy',0)
        print(f"{phase} epoch={epoch} loss={loss:.4f} val_air_acc={air:.4f} val_public_acc={public:.4f} score={validation['selection_score']:.4f} best={improved}",flush=True)
        progress({'phase':phase,'epoch':epoch,'best_score':best,'best_epoch':best_epoch})
        return improved

    for param in model.features.parameters():param.requires_grad=False
    features,labels,expanded=cache_features(model,train_rows,c['cached_augmentation_variants'],c['batch_size'],device,
                                           Path(a.cache_dir)/'train_features.pt',progress)
    val_features,val_labels,_=cache_features(model,val_rows,1,c['batch_size'],device,
                                           Path(a.cache_dir)/'val_features.pt',progress)
    expanded_weights=balanced_source_weights(expanded,c['camera_share_within_class'])
    sampler=WeightedRandomSampler(expanded_weights,len(train_rows),replacement=True)
    dataset=TensorDataset(features,labels,torch.arange(len(expanded)))
    loader=DataLoader(dataset,batch_size=c['head_batch_size'],sampler=sampler,num_workers=0)
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=c['head_learning_rate'],weight_decay=c['weight_decay'])
    criterion=torch.nn.CrossEntropyLoss()
    stale=0
    for epoch in range(1,c['head_epochs']+1):
        global_epoch+=1;epoch_start=time.perf_counter();model.classifier.train()
        total_loss,total,source_counts=0.0,0,Counter()
        for x,y,indices in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model.classifier(x.to(device)),y.to(device))
            loss.backward();optimizer.step()
            total_loss+=float(loss)*len(y);total+=len(y)
            source_counts.update(expanded[i]['source'] for i in indices.tolist())
        validation=cached_evaluation(val_features,val_labels)
        improved=record('head',epoch,total_loss/total,validation,source_counts,time.perf_counter()-epoch_start)
        stale=0 if improved else stale+1
        if stale>=c['patience']:break

    model.load_state_dict(torch.load(output,map_location=device,weights_only=True)['state_dict'])
    for param in model.features.parameters():param.requires_grad=True
    optimizer=torch.optim.AdamW([{'params':model.features.parameters(),'lr':c['feature_learning_rate']},
                                {'params':model.classifier.parameters(),'lr':c['finetune_head_learning_rate']}],weight_decay=c['weight_decay'])

    class IndexedDataset:
        def __init__(self):self.base=GlyphDataset(train_rows,transform(True))
        def __len__(self):return len(self.base)
        def __getitem__(self,index):
            x,y=self.base[index]
            return x,y,index

    loader=DataLoader(IndexedDataset(),batch_size=c['batch_size'],
        sampler=WeightedRandomSampler(weights,len(train_rows),replacement=True),num_workers=0)
    val_loader=DataLoader(GlyphDataset(val_rows,transform()),batch_size=c['batch_size'],num_workers=0)
    stale=0
    for epoch in range(1,c['finetune_epochs']+1):
        global_epoch+=1;epoch_start=time.perf_counter();model.train()
        total_loss,total,source_counts=0.0,0,Counter()
        for step,(x,y,indices) in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss=criterion(model(x.to(device)),y.to(device));loss.backward();optimizer.step()
            total_loss+=float(loss)*len(y);total+=len(y)
            source_counts.update(train_rows[i]['source'] for i in indices.tolist())
            if step%40==0:
                print(f'finetune epoch={epoch} batch={step+1}/{len(loader)}',flush=True)
                progress({'phase':'finetune','epoch':epoch,'batch':step+1,'batches':len(loader),'best_score':best})
        model.eval();truth,predictions=[],[]
        with torch.inference_mode():
            for x,y in val_loader:
                predictions.extend(model(x.to(device)).argmax(1).cpu().tolist());truth.extend(y.tolist())
        validation=prediction_metrics(val_rows,truth,predictions)
        improved=record('finetune',epoch,total_loss/total,validation,source_counts,time.perf_counter()-epoch_start)
        stale=0 if improved else stale+1
        if stale>=c['patience']:break
    details.update({'status':'complete','best_score':best,'best_epoch':best_epoch,'history':history,
                    'elapsed_seconds':time.perf_counter()-started,'checkpoint_sha256':hashlib.sha256(output.read_bytes()).hexdigest()})
    write_json(report_dir/'training_report.json',details)
    write_json(report_dir/'progress.json',{'status':'complete','best_score':best,'best_epoch':best_epoch,
               'elapsed_seconds':details['elapsed_seconds'],'checkpoint':str(output)})
    print(f'COMPLETE checkpoint={output} best_score={best:.4f} elapsed_s={details["elapsed_seconds"]:.1f}',flush=True)


if __name__=='__main__':main()
