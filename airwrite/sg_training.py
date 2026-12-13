"""Source-balanced training of S/G versus OTHER on frozen CNN features."""
import copy
from collections import Counter

from .sg_specialist import SGSpecialist,build_sg_head,propose_sg_logits,confident_personal_mask


def fit_sg_specialist(features,rows,val_features,validation,parent_head,metric,progress):
    import torch
    from torch.utils.data import DataLoader,TensorDataset,WeightedRandomSampler
    torch.manual_seed(202612135)
    labels=torch.tensor([0 if r['label']=='S' else 1 if r['label']=='G' else 2 for r in rows])
    def group(r):
        if r['label'] not in ('S','G'):
            if r['label'] in ('R','T'):return 'other_known'
            if r['source']=='kaggle':return 'other_public'
            if r['source']=='synthetic_hard_unknown':return 'other_spiral'
            if r['source']=='synthetic_closed_unknown':return 'other_closed'
            return 'other_derived'
        suffix='personal' if r.get('user_approved') else r.get('kind') if r['source']=='derived_known' else r['source']
        return r['label']+'/'+suffix
    counts=Counter(group(r) for r in rows)
    masses={'other_known':.15,'other_public':.10,'other_derived':.15,'other_spiral':.10,'other_closed':.10}
    for label in ('S','G'):
        for source,mass in [('air',.25),('air_sparse',.20),('kaggle',.15),('public_stroke_known',.10),('personal',.30)]:
            masses[label+'/'+source]=.2*mass
    weights=[masses[group(r)]/counts[group(r)] for r in rows]
    sampler=WeightedRandomSampler(weights,6000,replacement=True,generator=torch.Generator().manual_seed(135))
    loader=DataLoader(TensorDataset(features.float(),labels),batch_size=256,sampler=sampler)
    head=build_sg_head(features.shape[1],128)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    with torch.inference_mode():
        base_logits=parent_head(val_features)
        base_adjusted,initial=metric.apply(base_logits,val_features)
        blocked_personal=confident_personal_mask(base_adjusted,initial['personal_hit'])
        normalized=torch.nn.functional.normalize(val_features.float(),dim=1)
        known=torch.stack([(1-normalized@metric.known[metric.labels==c].T).clamp_min(0).min(1).values for c in range(4)],1)
        unknown=(1-normalized@metric.unknown.T).clamp_min(0).min(1).values
    truth=torch.tensor([{'S':0,'G':1,'R':2,'T':3,'UNKNOWN':4}[r['label']] for r in validation])
    camera=torch.tensor([r['source']=='air' or r.get('kind')=='air_sparse' for r in validation])
    def score_candidate(logits):
        p=logits.softmax(1);values,indices=p.topk(2,dim=1);pred=indices[:,0]
        distance=known.gather(1,pred.clamp_max(3)[:,None]).flatten()
        passed=(pred!=4)&(distance<=metric.max_distance[pred.clamp_max(3)])&(distance<=metric.ratio*unknown.clamp_min(1e-8))
        accepted=passed&(values[:,0]>=.95)&((values[:,0]-values[:,1])>=.9)
        wrong=accepted&(pred!=truth)
        safe=not bool((wrong&(camera|(truth==4))).any())
        correct=accepted&(pred==truth)
        score=.8*float(correct[camera].float().mean())+.2*float(correct[(truth!=4)&~camera].float().mean())
        return safe,score,int(correct[camera].sum()),int((accepted&(truth==4)).sum())
    baseline=score_candidate(base_adjusted)
    best=None;history=[];stale=0
    for epoch in range(1,41):
        head.train();loss_sum=0.
        for batch,target in loader:
            optimizer.zero_grad(set_to_none=True);loss=torch.nn.functional.cross_entropy(head(batch),target)
            loss.backward();optimizer.step();loss_sum+=float(loss)*len(target)
        head.eval()
        with torch.inference_mode():
            probabilities=head(val_features).softmax(1)
            choices=[]
            for threshold in (.99,.995,.999,.9995,.9999,.99999):
                proposal,hit=propose_sg_logits(base_logits,probabilities,threshold,blocked=blocked_personal)
                fused=base_adjusted.clone();fused[:,:2]=torch.maximum(fused[:,:2],proposal[:,:2])
                safe,score,correct,far=score_candidate(fused)
                if safe:choices.append((score,threshold,correct,far,int(hit.sum())))
        selected=max(choices,key=lambda v:(v[0],v[1])) if choices else None
        item={'epoch':epoch,'loss':loss_sum/6000,'selected':selected,'baseline_score':baseline[1]}
        history.append(item)
        if selected and (best is None or selected[0]>best['score']+1e-7):
            best={'score':selected[0],'threshold':selected[1],'epoch':epoch,'state':copy.deepcopy(head.state_dict()),'camera_correct':selected[2]};stale=0
        else:stale+=1
        if epoch%5==0:print(f'SG epoch={epoch} selection={selected} baseline={baseline[1]:.4f}',flush=True)
        progress({'phase':'sg_specialist','epoch':epoch,'selected':selected,'baseline':baseline})
        if best is not None and stale>=10:break
    if best is None or best['score']<=baseline[1]+1e-7:
        raise ValueError('No S/G specialist improves held-out acceptance at zero validation unknown acceptance')
    spec={'version':SGSpecialist.VERSION,'input_dim':features.shape[1],'hidden_dim':128,
          'threshold':best['threshold'],'state_dict':best['state']}
    return spec,{'best_epoch':best['epoch'],'score':best['score'],'threshold':best['threshold'],
        'baseline':baseline,'camera_correct':best['camera_correct'],'history':history,
        'expected_group_mass':masses,'test_used_for_selection':False,'personal_samples_used_for_validation':False}
