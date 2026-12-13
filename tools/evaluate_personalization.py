"""Frozen candidate checks after explicit S/G personalization.

Personal S/G are training-fit checks. Old development test and synthetic stress
are regression gates, not fresh-user accuracy or threshold-selection inputs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from airwrite.calibrate import operating_metrics
from airwrite.data import CLASSES,read_manifest
from airwrite.images import render
from airwrite.model import Classifier,model_hash
from airwrite.personalization_data import APPROVED_EXAMPLES
from airwrite.train_engine import write_json


def family(name):
    if name=='triangle':return [[[-.4,.4],[0,-.4],[.4,.4],[-.4,.4]]]
    if name=='rectangle':return [[[-.4,-.3],[.4,-.3],[.4,.3],[-.4,.3],[-.4,-.3]]]
    if name=='diamond':return [[[0,-.4],[.3,0],[0,.4],[-.3,0],[0,-.4]]]
    if name=='star':
        t=np.arange(6)*4*np.pi/5-np.pi/2
        return [np.column_stack([.4*np.cos(t),.4*np.sin(t)]).tolist()]
    if name=='spiral':
        t=np.linspace(0,5*np.pi,130);r=np.linspace(.03,.4,len(t))
        return [np.column_stack([r*np.cos(t),r*np.sin(t)]).tolist()]
    if name=='parallel_lines':return [[[-.2,-.4],[-.2,.4]],[[.2,-.4],[.2,.4]]]
    if name=='question_mark':
        t=np.linspace(np.pi,0,30);arc=np.column_stack([.25*np.cos(t),-.2-.2*np.sin(t)]).tolist()
        return [arc+[[.06,0],[0,.18]],[[0,.38],[.003,.383]]]
    if name=='double_zigzag':return [[[-.4,-.3],[.4,-.3],[-.4,0],[.4,0],[-.4,.3],[.4,.3]]]
    raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',default='models/experiments/personalized_v5/classifier.pt')
    parser.add_argument('--report-dir',default='reports/experiments/personalized_v5')
    args=parser.parse_args()
    torch.set_num_threads(2)
    checkpoints={'v2':Path('models/experiments/unknown_exposure/classifier.pt'),
                 'candidate':Path(args.candidate)}
    classifiers={key:Classifier(path,path.with_name('calibration.json')) for key,path in checkpoints.items()}
    old,new=classifiers.values()
    assert all(torch.equal(v,new.model.features.state_dict()[k]) for k,v in old.model.features.state_dict().items())
    hashes={key:model_hash(path) for key,path in checkpoints.items()}
    def batch_predict(images):
        probs={key:[] for key in classifiers}
        with torch.inference_mode():
            for start in range(0,len(images),32):
                batch=torch.stack([old.transform(image) for image in images[start:start+32]])
                features=old.model.avgpool(old.model.features(batch)).flatten(1)
                for key,c in classifiers.items():
                    logits=c.model.classifier(features)
                    gate=None
                    if c.personal_layer is not None:logits,gate=c.personal_layer.apply(logits,features)
                    operating=logits.softmax(1)
                    # operating_metrics consumes final reject decisions. A metric
                    # veto becomes UNKNOWN here; this is not raw-softmax accuracy.
                    if gate is not None:
                        operating[~gate['passed']]=0;operating[~gate['passed'],4]=1
                    probs[key].extend(operating.tolist())
        return probs
    def decision(p,c):
        order=np.argsort(p)[::-1];label=CLASSES[int(order[0])]
        score=float(p[order[0]]);margin=float(p[order[0]]-p[order[1]])
        accepted=label!='UNKNOWN' and score>=c.calibration['threshold'] and margin>=c.calibration['margin']
        return {'label':label,'score':score,'margin':margin,'accepted':accepted,'decision_label':label if accepted else 'UNKNOWN'}
    personal=[]
    for sample_id,label in APPROVED_EXAMPLES.items():
        with Image.open(Path('data/live_eval')/(sample_id+'.png')) as image:
            results={key:c.predict(image,include_probabilities=True) for key,c in classifiers.items()}
        personal.append({'id':sample_id,'expected':label,'used_for_training':True,'results':results})
    negative_ids=['e1496f03-9815-4b71-8f8a-3573082c123a','3a11376c-40a5-47c5-a13c-f9eb17377bf3',
        '2a0e8d0a-5deb-44d7-a48e-95416789a091','83b64700-9da4-4564-bee5-8eb2a2520048',
        '66ebcdfc-c812-499a-800b-9b1295b722c2','18820f37-9e0a-4657-aa8f-f382d861eeaf']
    regressions=[]
    for sample_id in negative_ids:
        with Image.open(Path('data/live_eval')/(sample_id+'.png')) as image:
            results={key:c.predict(image) for key,c in classifiers.items()}
        regressions.append({'id':sample_id,'expected':'UNKNOWN','used_for_training':False,'results':results})
    test=read_manifest('data/development_splits/test.jsonl')
    images=[]
    for row in test:
        with Image.open(row['resolved_path']) as image:images.append(image.convert('L'))
    probs=batch_predict(images)
    metrics={key:{source:operating_metrics([{**r,'probabilities':p} for r,p in zip(test,probs[key]) if r['source']==source],
        c.calibration['threshold'],c.calibration['margin']) for source in ('air','kaggle')} for key,c in classifiers.items()}
    for key,c in classifiers.items():
        metrics[key]['air_by_class']={label:operating_metrics([{**r,'probabilities':p} for r,p in zip(test,probs[key])
            if r['source']=='air' and r['label']==label],c.calibration['threshold'],c.calibration['margin']) for label in CLASSES[:4]}
    rng=np.random.default_rng(726149)
    names=['triangle','rectangle','diamond','star','spiral','parallel_lines','question_mark','double_zigzag']
    stress_images=[];families=[]
    for name in names:
        for _ in range(40):
            angle=rng.uniform(-np.pi,np.pi) if name in ('triangle','rectangle','diamond','star','parallel_lines') else rng.uniform(-.22,.22)
            matrix=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            sx,sy=rng.uniform(.75,1.25,2);strokes=[]
            for stroke in family(name):
                p=np.asarray(stroke)*[sx,sy];p=p@matrix.T;p+=rng.normal(0,.005,p.shape);strokes.append(p.tolist())
            stress_images.append(render(strokes));families.append(name)
    stress_probs=batch_predict(stress_images)
    stress={key:{name:sum(decision(p,c)['accepted'] for family_name,p in zip(families,stress_probs[key]) if family_name==name)
                  for name in names} for key,c in classifiers.items()}
    checks={'personal_train_examples_accepted':all(r['results']['candidate']['accepted'] and r['results']['candidate']['label']==r['expected'] for r in personal),
        'previous_six_unknown_rejected':all(not r['results']['candidate']['accepted'] for r in regressions),
        'old_air_correct_accept_not_lower':metrics['candidate']['air']['correct_accept']>=metrics['v2']['air']['correct_accept'],
        'old_public_unknown_false_accept_not_higher':metrics['candidate']['kaggle']['unknown_accept']<=metrics['v2']['kaggle']['unknown_accept'],
        'public_unknown_false_accept_zero':metrics['candidate']['kaggle']['unknown_accept']==0,
        'stress_false_accept_not_higher':sum(stress['candidate'].values())<=sum(stress['v2'].values()),
        'stress_false_accept_zero':sum(stress['candidate'].values())==0,
        'threshold_margin_unchanged':all(c.calibration['threshold']==.95 and c.calibration['margin']==.9 for c in classifiers.values()),
        'checkpoints_not_modified':all(model_hash(path)==hashes[key] for key,path in checkpoints.items())}
    report={'schema':'airwrite-personalization-evaluation-v1','checkpoint_sha256':hashes,
        'personal_training_fit':personal,'previous_unknown_regressions':regressions,'old_development_test':metrics,
        'synthetic_stress_320':stress,'checks':checks,'promotion_gate_passed':all(checks.values()),
        'new_camera_accuracy_measured':False,'scope':'Personal examples are TRAIN; old development test/stress are regression gates. Fresh writing is still required.'}
    write_json(Path(args.report_dir)/'evaluation.json',report)
    print(json.dumps({'checks':checks,'personal':[{ 'expected':r['expected'],'v2':r['results']['v2']['score'],
        'candidate_score':r['results']['candidate']['score'],'candidate_label':r['results']['candidate']['label']} for r in personal],
        'old_test':metrics,'stress_total':{k:sum(v.values()) for k,v in stress.items()}},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
