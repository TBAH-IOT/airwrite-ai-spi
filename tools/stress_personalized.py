"""Additional frozen-model geometric diagnostics; never fitting or calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from airwrite.images import render
from airwrite.model import Classifier,model_hash
from airwrite.train_engine import write_json


def shape(name):
    t=np.linspace(0,2*np.pi,100)
    if name=='heart':
        x=np.sin(t)**3;y=-(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))/16
        return [np.column_stack([x*.4,y*.4]).tolist()]
    if name=='infinity':return [np.column_stack([.4*np.sin(t),.3*np.sin(2*t)]).tolist()]
    if name=='clover':
        r=.3+.11*np.cos(3*t)
        return [np.column_stack([r*np.cos(t),r*np.sin(t)]).tolist()]
    if name=='hash_grid':return [[[-.4,-.15],[.4,-.15]],[[-.4,.15],[.4,.15]],[[-.15,-.4],[-.15,.4]],[[.15,-.4],[.15,.4]]]
    if name=='right_arrow':return [[[-.4,0],[.4,0]],[[.05,-.3],[.4,0],[.05,.3]]]
    if name=='pentagon':
        t=np.linspace(0,2*np.pi,6)-np.pi/2
        return [np.column_stack([.4*np.cos(t),.4*np.sin(t)]).tolist()]
    raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--calibration')
    parser.add_argument('--output',default='reports/experiments/personalized_v5/additional_stress.json')
    args=parser.parse_args()
    torch.set_num_threads(2)
    config=json.loads(Path('config/recognition.json').read_text(encoding='utf-8'))
    assert len(config['models'])==1
    spec=dict(config['models'][0])
    if args.checkpoint:spec['checkpoint']=args.checkpoint
    if args.calibration:spec['calibration']=args.calibration
    elif args.checkpoint:spec['calibration']=str(Path(args.checkpoint).with_name('calibration.json'))
    before=model_hash(spec['checkpoint'])
    classifier=Classifier(spec['checkpoint'],spec['calibration'])
    names=['heart','infinity','clover','hash_grid','right_arrow','pentagon']
    rng=np.random.default_rng(202612133)
    images=[];samples=[]
    for name in names:
        for index in range(40):
            angle=rng.uniform(-.2,.2);rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            scale=rng.uniform(.75,1.25,2);strokes=[]
            for stroke in shape(name):
                points=np.asarray(stroke)*scale;points=points@rotation.T;points+=rng.normal(0,.003,points.shape)
                strokes.append(points.tolist())
            images.append(render(strokes));samples.append({'id':f'{name}-{index}','family':name,'label':'UNKNOWN'})
    counts={name:0 for name in names}
    with torch.inference_mode():
        for start in range(0,len(images),32):
            batch=torch.stack([classifier.transform(image) for image in images[start:start+32]])
            features=classifier.model.avgpool(classifier.model.features(batch)).flatten(1)
            logits=classifier.model.classifier(features)
            logits,novelty=classifier.personal_layer.apply(logits,features)
            probabilities=logits.softmax(1);values,indices=probabilities.topk(2,dim=1)
            accepted=(indices[:,0]!=4)&(values[:,0]>=classifier.calibration['threshold'])&((values[:,0]-values[:,1])>=classifier.calibration['margin'])&novelty['passed']
            for offset in range(len(batch)):
                row=samples[start+offset];row.update(label_predicted=classifier.classes[int(indices[offset,0])],
                    score=float(values[offset,0]),accepted=bool(accepted[offset]),novelty_passed=bool(novelty['passed'][offset]))
                counts[row['family']]+=int(accepted[offset])
    report={'seed':202612133,'checkpoint_sha256':before,'total':len(samples),'false_accept':sum(counts.values()),
        'by_family':counts,'samples':samples,'used_for_training_or_calibration':False,
        'scope':'Constructed geometric diagnostic shapes, not real-camera or open-world accuracy.'}
    assert model_hash(spec['checkpoint'])==before
    write_json(args.output,report)
    print(json.dumps({key:value for key,value in report.items() if key!='samples'},indent=2))


if __name__=='__main__':main()
