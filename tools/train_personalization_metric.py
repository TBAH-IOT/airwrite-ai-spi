"""Fit local S/G handwriting support while keeping the parent CNN unchanged.

Only explicitly approved S/G enter personal training. Unknown support examples
come from original training. Validation selects rejection operating points.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from airwrite.calibrate import operating_metrics
from airwrite.data import CLASSES,read_manifest
from airwrite.model import model_hash
from airwrite.personalization_data import APPROVED_EXAMPLES,prepare_spiral_negatives,prepare_closed_negatives,prepare_personalization
from airwrite.personalized_metric import PersonalizedMetric
from airwrite.train_engine import write_json,cache_features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--output',default='models/experiments/personalized_v5')
    parser.add_argument('--data-dir',default='data/experiments/personalized_v5')
    parser.add_argument('--report-dir',default='reports/experiments/personalized_v5')
    parser.add_argument('--train-sg-specialist',action='store_true')
    args=parser.parse_args();torch.set_num_threads(2)
    cache=Path(args.cache_dir)
    parent=Path('models/experiments/unknown_exposure/classifier.pt')
    state=torch.load(parent,weights_only=True,map_location='cpu')
    from airwrite.model import build_model
    model=build_model();model.load_state_dict(state['state_dict']);model.eval()
    personal_root=Path(args.data_dir)
    personal_report=prepare_personalization('data/development_splits/train.jsonl',
        'data/development_splits/val.jsonl',personal_root,'data/live_eval',APPROVED_EXAMPLES)
    def personal_features(role):
        manifest=personal_root/f'{role}.jsonl'
        rows=read_manifest(manifest)
        fingerprint=hashlib.sha256(manifest.read_bytes()).hexdigest()[:16]
        target=cache/f'personal_{role}_{fingerprint}.pt'
        if target.is_file():
            cached=torch.load(target,weights_only=True)
            assert cached['labels'].tolist()==[CLASSES.index(r['label']) for r in rows]
            return cached['features']
        return cache_features(model,rows,1,32,'cpu',target,lambda fields:None)[0]
    spiral_root=Path('data/experiments/personalized_spirals')
    spiral_report=prepare_spiral_negatives(spiral_root)
    spiral_train=read_manifest(spiral_root/'train.jsonl');spiral_val=read_manifest(spiral_root/'val.jsonl')
    def spiral_features(rows,name):
        path=cache/name
        if path.is_file():return torch.load(path,weights_only=True)['features']
        return cache_features(model,rows,1,32,'cpu',path,lambda fields:None)[0]
    spiral_x=spiral_features(spiral_train,'metric_spiral_train.pt')
    spiral_vx=spiral_features(spiral_val,'metric_spiral_val.pt')
    closed_root=Path('data/experiments/personalized_closed')
    closed_report=prepare_closed_negatives(closed_root)
    closed_train=read_manifest(closed_root/'train.jsonl');closed_val=read_manifest(closed_root/'val.jsonl')
    closed_x=spiral_features(closed_train,'metric_closed_train_v1.pt')
    closed_vx=spiral_features(closed_val,'metric_closed_val_v1.pt')
    train=read_manifest('data/development_splits/train.jsonl')
    positive=read_manifest(personal_root/'train.jsonl')
    val=read_manifest('data/development_splits/val.jsonl')
    neg_val=read_manifest('data/experiments/unknown_exposure/val.jsonl')
    pos_val=read_manifest(personal_root/'val.jsonl')
    tx=torch.load(cache/'train_features.pt',weights_only=True)['features'][:len(train)]
    nx=torch.load(cache/'unknown_train.pt',weights_only=True)['features'][:len(read_manifest('data/experiments/unknown_exposure/train.jsonl'))]
    px=personal_features('train')
    vx=torch.cat([torch.load(cache/name,weights_only=True)['features'] for name in
        ('val_features.pt','unknown_val.pt')]+[personal_features('val')])
    vx=torch.cat([vx,spiral_vx,closed_vx])
    validation=val+neg_val+pos_val+spiral_val+closed_val
    assert len(vx)==len(validation)
    normalize=lambda x:torch.nn.functional.normalize(x.float(),dim=1)
    air=[i for i,r in enumerate(train) if r['source']=='air']
    original_indices=[i for i,r in enumerate(positive) if r['kind']=='personal_original']
    assert {positive[i]['parent_id'] for i in original_indices}==set(APPROVED_EXAMPLES)
    personal_indices=[]
    for original in original_indices:
        pool=[i for i,r in enumerate(positive) if r.get('user_approved') and
              r['parent_id']==positive[original]['parent_id']]
        values=normalize(px[pool]);selected=[pool.index(original)]
        minimum=(1-values@values[selected[0]]).clamp_min(0)
        for _ in range(min(4,len(pool)-1)):
            index=int(minimum.argmax());selected.append(index)
            minimum=torch.minimum(minimum,(1-values@values[index]).clamp_min(0))
        personal_indices.extend(pool[i] for i in selected)
    extra=sorted(set([i for i,r in enumerate(positive) if r['kind']=='public_stroke_known']+personal_indices))
    # Add representative public known styles so the rejection gate does not
    # collapse into accepting only the original camera domain.
    public=[]
    for label in CLASSES[:4]:
        pool=[i for i,r in enumerate(train) if r['source']=='kaggle' and r['label']==label]
        values=normalize(tx[pool]);center=normalize(values.mean(0,keepdim=True))[0]
        selected=[int((values@center).argmax())]
        minimum=(1-values@values[selected[0]]).clamp_min(0)
        for _ in range(min(64,len(pool))-1):
            index=int(minimum.argmax());selected.append(index)
            minimum=torch.minimum(minimum,(1-values@values[index]).clamp_min(0))
        public.extend(pool[i] for i in selected)
    known=normalize(torch.cat([tx[air+public],px[extra]]))
    known_labels=torch.tensor([CLASSES.index(train[i]['label']) for i in air+public]+[CLASSES.index(positive[i]['label']) for i in extra])
    unknown=normalize(torch.cat([tx[[i for i,r in enumerate(train) if r['label']=='UNKNOWN']],nx,spiral_x,closed_x]))
    personal=normalize(px[personal_indices]);personal_labels=torch.tensor([CLASSES.index(positive[i]['label']) for i in personal_indices])
    radii=[];amplitudes=[]
    with torch.inference_mode():
        personal_logits=model.classifier(px[personal_indices])
        val_logits=model.classifier(vx)
    all_known=normalize(torch.cat([tx,px]));all_labels=torch.tensor([CLASSES.index(r['label']) for r in train+positive])
    for j,index in enumerate(personal_indices):
        label=positive[index]['label'];label_index=CLASSES.index(label)
        members=[i for i,r in enumerate(positive) if r.get('user_approved') and r['parent_id']==positive[index]['parent_id']]
        positive_distance=(1-normalize(px[members])@personal[j]).clamp_min(0)
        opposing=torch.cat([unknown,all_known[all_labels!=label_index]])
        minimum=float((1-opposing@personal[j]).clamp_min(0).min())
        radius=min(float(torch.quantile(positive_distance,.75)),minimum*.65)
        if radius<=1e-4:raise ValueError('Personal example is not separated from opposing training support')
        radii.append(radius)
        others=personal_logits[j].clone();others[label_index]=-torch.inf
        required=float(torch.logsumexp(others,0)+math.log(.995/.005)-personal_logits[j,label_index])
        amplitudes.append(min(30.,max(0.,required+.25)))
    norm_val=normalize(vx)
    max_distance=[]
    for label in range(4):
        indices=[i for i,r in enumerate(validation) if CLASSES.index(r['label'])==label]
        distance=(1-norm_val[indices]@known[known_labels==label].T).clamp_min(0).min(1).values
        max_distance.append(float(torch.quantile(distance,.99))*1.1)
    spec={'version':PersonalizedMetric.VERSION,'aggregation':'max_per_class','known_prototypes':known.half(),'known_labels':known_labels,
          'unknown_prototypes':unknown.half(),'personal_prototypes':personal.half(),'personal_labels':personal_labels,
          'personal_radii':torch.tensor(radii),'personal_amplitudes':torch.tensor(amplitudes),
          'max_distance':torch.tensor(max_distance),'ratio':1.}
    layer=PersonalizedMetric(spec)
    with torch.inference_mode():adjusted,details=layer.apply(val_logits,vx)
    probs=adjusted.softmax(1)
    top=probs.topk(2,dim=1)
    base_accept=(top.indices[:,0]!=4)&(top.values[:,0]>=.95)&((top.values[:,0]-top.values[:,1])>=.9)
    truth=torch.tensor([CLASSES.index(r['label']) for r in validation])
    camera=torch.tensor([r['source']=='air' or r.get('kind')=='air_sparse' for r in validation])
    unknown_mask=truth==4
    candidates=[]
    for ratio in [i/100 for i in range(35,101)]:
        accepted=base_accept&(details['known_distance']<=details['distance_limit'])&(details['ratio']<=ratio)
        wrong=accepted&(top.indices[:,0]!=truth)
        false_unknown=int((accepted&unknown_mask).sum())
        if false_unknown or (wrong&camera).any():continue
        correct=accepted&(top.indices[:,0]==truth)
        score=.8*float(correct[camera].float().mean())+.2*float(correct[(truth!=4)&~camera].float().mean())
        candidates.append((score,-ratio,ratio,accepted))
    if not candidates:raise ValueError('No operating point rejects all validation unknowns')
    best=max(candidates,key=lambda x:x[:2]);spec['ratio']=best[2]
    specialist_report=None
    if args.train_sg_specialist:
        from airwrite.sg_training import fit_sg_specialist
        negative_train=read_manifest('data/experiments/unknown_exposure/train.jsonl')
        def sg_progress(fields):write_json(Path(args.report_dir)/'sg_progress.json',fields)
        specialist,specialist_report=fit_sg_specialist(torch.cat([tx,nx,px,spiral_x,closed_x]),
            train+negative_train+positive+spiral_train+closed_train,vx,validation,model.classifier,PersonalizedMetric(spec),sg_progress)
        spec['sg_specialist']=specialist
        with torch.inference_mode():adjusted,details=PersonalizedMetric(spec).apply(val_logits,vx)
        probs=adjusted.softmax(1);top=probs.topk(2,dim=1)
        accepted=(top.indices[:,0]!=4)&(top.values[:,0]>=.95)&((top.values[:,0]-top.values[:,1])>=.9)&details['passed']
    else:accepted=best[3]
    final=top.indices[:,0]
    counts={'known':int((truth!=4).sum()),'unknown':int(unknown_mask.sum()),
        'known_correct_accept':int((accepted&(truth!=4)&(final==truth)).sum()),
        'known_wrong_accept':int((accepted&(truth!=4)&(final!=truth)).sum()),
        'unknown_false_accept':int((accepted&unknown_mask).sum()),
        'camera_correct_accept':int((accepted&camera&(final==truth)).sum()),'camera_total':int(camera.sum())}
    result=copy.deepcopy(state)
    result.update(personalization=spec,parent_checkpoint_sha256=model_hash(parent),
        training_scope=['explicit-user-personalization-S-G','frozen-CNN','known-unknown-metric-support'],
        new_real_personal_samples=len(APPROVED_EXAMPLES),explicit_personal_training_examples=dict(APPROVED_EXAMPLES))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    torch.save(result,out/'classifier.pt')
    calibration={'checkpoint_sha256':model_hash(out/'classifier.pt'),'threshold':.95,'margin':.9,
        'deployment_confirmed':False,'air_unknown_validation_samples':0,
        'scope':['personalized-development','prototype-support-validation'],
        'personal_training_samples':len(APPROVED_EXAMPLES),'personal_samples_used_for_validation':False,
        'metric_ratio':best[2],'validation_metrics':counts,
        'policy':'Frozen parent CNN; local S/G regions fit from approved train examples; metric rejection chosen to have zero empirical validation unknown acceptance. Not an open-world guarantee.'}
    write_json(out/'calibration.json',calibration)
    write_json(Path(args.report_dir)/'metric_training.json',{
        'method':PersonalizedMetric.VERSION,'parent_checkpoint_sha256':model_hash(parent),
        'checkpoint_sha256':calibration['checkpoint_sha256'],'personal_examples':dict(APPROVED_EXAMPLES),
        'personal_samples_are_training_not_test':True,'personal_radii':radii,'personal_amplitudes':amplitudes,
        'personal_preparation':personal_report,'personal_anchor_count':len(personal_indices),
        'sg_specialist':specialist_report,
        'known_support_count':len(known),'unknown_support_count':len(unknown),'calibration':calibration,
        'unknown_sources':'original train public + derived train + separate synthetic spiral/closed train only',
        'spiral_preparation':spiral_report,'closed_preparation':closed_report,'test_used_for_training_or_calibration':False,
        'unapproved_live_used':False,'cnn_weights_changed':False})
    print(json.dumps({'done':True,'bytes':(out/'classifier.pt').stat().st_size,'calibration':calibration},indent=2))


if __name__=='__main__':main()
