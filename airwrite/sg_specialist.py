"""Learned S/G/OTHER head. It proposes S/G; the unknown support gate still vetoes."""


def build_sg_head(input_dim=576,hidden_dim=128):
    import torch.nn as nn
    return nn.Sequential(nn.LayerNorm(input_dim),nn.Linear(input_dim,hidden_dim),
                         nn.Hardswish(),nn.Dropout(.1),nn.Linear(hidden_dim,3))


def confident_personal_mask(logits,personal_hit):
    values,indices=logits.softmax(1).topk(2,dim=1)
    return personal_hit&(indices[:,0]<2)&(values[:,0]>=.95)&((values[:,0]-values[:,1])>=.9)


def propose_sg_logits(logits,probabilities,threshold,blocked=None):
    import torch
    values,labels=probabilities.max(1)
    parent=logits.argmax(1)
    allowed=(labels<2)&(values>=threshold)&((parent==0)|(parent==1)|(parent==4))
    if blocked is not None:allowed&=~blocked
    proposed=logits.clone()
    for label in (0,1):
        selected=allowed&(labels==label)
        if not selected.any():continue
        others=logits[selected].clone();others[:,label]=-torch.inf
        p=values[selected].clamp(1e-6,1-1e-6)
        evidence=torch.logsumexp(others,1)+torch.log(p/(1-p))
        proposed[selected,label]=torch.maximum(logits[selected,label],evidence)
    return proposed,allowed


class SGSpecialist:
    VERSION='sg-other-head-v1'

    def __init__(self,spec,device='cpu'):
        import math
        if spec.get('version')!=self.VERSION:raise ValueError('Unsupported S/G head')
        self.threshold=float(spec['threshold'])
        if not math.isfinite(self.threshold) or not .99<=self.threshold<=.99999:
            raise ValueError('Invalid S/G confidence threshold')
        self.model=build_sg_head(int(spec['input_dim']),int(spec['hidden_dim']))
        self.model.load_state_dict(spec['state_dict']);self.model.to(device).eval()

    def apply(self,logits,features,blocked=None):
        probabilities=self.model(features.float()).softmax(1)
        return propose_sg_logits(logits,probabilities,self.threshold,blocked)
