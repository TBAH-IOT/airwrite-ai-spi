import pytest

torch=pytest.importorskip('torch')
from airwrite.sg_specialist import SGSpecialist,build_sg_head,propose_sg_logits,confident_personal_mask
from airwrite.personalized_metric import PersonalizedMetric
from test_personalized_metric import spec


def test_sg_proposal_requires_confidence_and_does_not_override_r_t_or_personal_hit():
    logits=torch.tensor([[0.,0,-1,-1,4.],[0.,0,6.,0,0],[0.,0,0,6.,0],[0.,0,-1,-1,4.]])
    p=torch.tensor([[.999,.0005,.0005]]*4)
    adjusted,active=propose_sg_logits(logits,p,.995,blocked=torch.tensor([False,False,False,True]))
    assert active.tolist()==[True,False,False,False]
    assert adjusted[0].argmax()==0 and torch.equal(adjusted[1:],logits[1:])
    _,active=propose_sg_logits(logits,torch.tensor([[.6,.1,.3]]*4),.995)
    assert not active.any()


def test_foreign_shape_is_still_vetoed_when_sg_head_is_overconfident():
    head=build_sg_head(3,4)
    with torch.no_grad():
        for value in head.parameters():value.zero_()
        head[-1].bias[0]=12
    data=spec()
    data['sg_specialist']={'version':SGSpecialist.VERSION,'input_dim':3,'hidden_dim':4,
        'threshold':.995,'state_dict':head.state_dict()}
    layer=PersonalizedMetric(data)
    adjusted,info=layer.apply(torch.tensor([[0.,0,-1,-1,4.]]),torch.tensor([[-1.,-1.,-1.]]))
    assert adjusted[0].argmax()==0 and info['sg_specialist_hit'][0]
    assert not info['passed'][0]


def test_invalid_specialist_threshold_is_rejected():
    with pytest.raises(ValueError):SGSpecialist({'version':SGSpecialist.VERSION,'threshold':.8})


def test_weak_personal_match_does_not_block_learned_sg_head():
    mask=confident_personal_mask(torch.tensor([[2.,0,0,0,1.],[12.,0,0,0,0.]]),torch.tensor([True,True]))
    assert mask.tolist()==[False,True]
