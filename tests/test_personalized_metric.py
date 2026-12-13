import copy

import pytest

torch=pytest.importorskip('torch')
from airwrite.personalized_metric import PersonalizedMetric
from test_recognition import FakeClassifier,make_recognizer,drawing


def spec():
    return {'version':PersonalizedMetric.VERSION,
        'known_prototypes':torch.tensor([[1.,0,0],[0,1.,0],[0,0,1.],[1.,1.,0]]),
        'known_labels':torch.tensor([0,1,2,3]),'unknown_prototypes':torch.tensor([[-1.,-1.,-1.]]),
        'personal_prototypes':torch.tensor([[1.,0,0],[0,1.,0]]),'personal_labels':torch.tensor([0,1]),
        'personal_radii':torch.tensor([.05,.05]),'personal_amplitudes':torch.tensor([10.,10.]),
        'max_distance':torch.tensor([.2,.2,.2,.2]),'ratio':.9}


def test_personal_region_is_local_and_unknown_gate_vetoes_confident_foreign_shape():
    layer=PersonalizedMetric(spec())
    base=torch.tensor([[-1.,0,0,0,4.],[7.,0,0,0,-1.]])
    adjusted,info=layer.apply(base,torch.tensor([[1.,0,0],[-1.,-1.,-1.]]))
    assert adjusted[0].argmax()==0 and info['passed'][0] and info['personal_hit'][0]
    assert torch.equal(adjusted[1],base[1])
    assert not info['passed'][1] and not info['personal_hit'][1]


def test_same_class_personal_support_uses_maximum_not_stacked_boost():
    data=spec();data['aggregation']='max_per_class'
    data['personal_prototypes']=torch.tensor([[1.,0,0],[1.,0,0],[0,1.,0]])
    data['personal_labels']=torch.tensor([0,0,1])
    data['personal_radii']=torch.tensor([.05,.05,.05])
    data['personal_amplitudes']=torch.tensor([10.,10.,10.])
    adjusted,_=PersonalizedMetric(data).apply(torch.tensor([[-1.,0,0,0,4.]]),torch.tensor([[1.,0,0]]))
    assert float(adjusted[0,0])==9.


@pytest.mark.parametrize('bad',['ratio','zero','shape','nonfinite','labels'])
def test_invalid_personal_layer_is_rejected(bad):
    data=spec()
    if bad=='ratio':data['ratio']=1.1
    if bad=='zero':data['unknown_prototypes'][:]=0
    if bad=='shape':data['personal_radii']=torch.tensor([.1])
    if bad=='nonfinite':data['personal_amplitudes'][0]=float('nan')
    if bad=='labels':data['known_labels']=torch.tensor([0,0,0,0])
    with pytest.raises(ValueError):PersonalizedMetric(data)


def test_metric_rejection_survives_recognizer_and_has_no_command_candidate():
    class Rejected(FakeClassifier):
        def predict(self,image,include_probabilities=False):
            result=super().predict(image,include_probabilities)
            result.update(accepted=False,rejection_reason='novelty_rejected')
            return result
    recognizer,_=make_recognizer(Rejected(score=.999,margin=.998))
    result=recognizer.recognize(drawing())['models']['full']
    assert result['decision_label']=='UNKNOWN' and result['command_candidate'] is None
    assert result['rejection_reason']=='novelty_rejected'
