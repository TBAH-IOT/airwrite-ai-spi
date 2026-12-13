"""A local personal handwriting layer and a learned known/unknown support gate.

The frozen CNN stays unchanged. Personal support regions are bounded by
opposing training examples. A separate nearest-support gate can only reject;
its operating point is selected on held-out validation, not personal examples.
"""
from __future__ import annotations


class PersonalizedMetric:
    VERSION='personal-rbf-support-v1'

    def __init__(self,spec,device='cpu'):
        import torch
        self.torch=torch
        if spec.get('version')!=self.VERSION:raise ValueError('Unsupported personal layer')
        self.known=spec['known_prototypes'].to(device=device,dtype=torch.float32)
        self.unknown=spec['unknown_prototypes'].to(device=device,dtype=torch.float32)
        self.personal=spec['personal_prototypes'].to(device=device,dtype=torch.float32)
        self.labels=spec['known_labels'].to(device=device,dtype=torch.long)
        self.personal_labels=spec['personal_labels'].to(device=device,dtype=torch.long)
        self.radii=spec['personal_radii'].to(device=device,dtype=torch.float32)
        self.amplitudes=spec['personal_amplitudes'].to(device=device,dtype=torch.float32)
        self.max_distance=spec['max_distance'].to(device=device,dtype=torch.float32)
        self.ratio=float(spec['ratio'])
        self.aggregation=spec.get('aggregation','sum')
        if self.aggregation not in ('sum','max_per_class'):raise ValueError('Invalid personal aggregation')
        tensors=(self.known,self.unknown,self.personal,self.radii,self.amplitudes,self.max_distance)
        if any(not torch.isfinite(v).all() for v in tensors):raise ValueError('Nonfinite personal layer')
        if any(v.ndim!=2 or not len(v) or (torch.linalg.vector_norm(v,dim=1)<1e-8).any()
               for v in (self.known,self.unknown,self.personal)):
            raise ValueError('Empty or zero personal support vector')
        if (self.known.ndim!=2 or self.unknown.ndim!=2 or self.personal.ndim!=2 or
            self.known.shape[1]!=self.unknown.shape[1] or self.known.shape[1]!=self.personal.shape[1] or
            self.labels.shape!=(len(self.known),) or self.personal_labels.shape!=(len(self.personal),) or
            self.radii.shape!=(len(self.personal),) or self.amplitudes.shape!=(len(self.personal),) or
            self.max_distance.shape!=(4,) or set(self.labels.tolist())!={0,1,2,3} or
            any(v not in (0,1) for v in self.personal_labels.tolist()) or
            not 0<self.ratio<=1 or (self.radii<=0).any() or (self.max_distance<=0).any() or
            (self.amplitudes<0).any() or (self.amplitudes>30).any() or not len(self.unknown)):
            raise ValueError('Invalid personal layer geometry')
        self.known=torch.nn.functional.normalize(self.known,dim=1)
        self.unknown=torch.nn.functional.normalize(self.unknown,dim=1)
        self.personal=torch.nn.functional.normalize(self.personal,dim=1)
        self.sg=None
        if spec.get('sg_specialist') is not None:
            from .sg_specialist import SGSpecialist
            self.sg=SGSpecialist(spec['sg_specialist'],device)

    def apply(self,logits,features):
        torch=self.torch
        normalized=torch.nn.functional.normalize(features.float(),dim=1)
        distances=(1-normalized@self.personal.T).clamp_min(0)
        hits=distances<=self.radii
        influence=torch.exp(-.5*(distances/self.radii)**2)*hits
        adjusted=logits.clone()
        if self.aggregation=='max_per_class':
            for label in self.personal_labels.unique().tolist():
                columns=self.personal_labels==label
                adjusted[:,label]+=(influence[:,columns]*self.amplitudes[columns]).max(1).values
        else:
            for j,label in enumerate(self.personal_labels.tolist()):
                adjusted[:,label]+=influence[:,j]*self.amplitudes[j]
        sg_hit=torch.zeros(len(features),dtype=torch.bool,device=features.device)
        if self.sg is not None:
            from .sg_specialist import confident_personal_mask
            proposal,sg_hit=self.sg.apply(logits,features,blocked=confident_personal_mask(adjusted,hits.any(1)))
            adjusted[:,:2]=torch.maximum(adjusted[:,:2],proposal[:,:2])
        known_distance=torch.stack([(1-normalized@self.known[self.labels==label].T).clamp_min(0).min(1).values
                                    for label in range(4)],dim=1)
        unknown_distance=(1-normalized@self.unknown.T).clamp_min(0).min(1).values
        predicted=adjusted.argmax(1)
        selected=known_distance.gather(1,predicted.clamp_max(3)[:,None]).flatten()
        limit=self.max_distance[predicted.clamp_max(3)]
        passed=(predicted!=4)&(selected<=limit)&(selected<=self.ratio*unknown_distance.clamp_min(1e-8))
        return adjusted,{'passed':passed,'known_distance':selected,'unknown_distance':unknown_distance,
            'distance_limit':limit,'ratio':selected/unknown_distance.clamp_min(1e-8),'personal_hit':hits.any(1),
            'sg_specialist_hit':sg_hit}
