"""Frozen-candidate stress test on synthetic families absent from training generator.

No fitting, calibration or modification of existing data/checkpoints happens here.
These are constructed shape tests, not real-camera accuracy measurements.
"""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw

from airwrite.images import render
from airwrite.model import Classifier,model_hash
from airwrite.train_engine import write_json

torch.set_num_threads(2)
rng=np.random.default_rng(726149)
root=Path('reports/experiments/unknown_exposure/stress_unseen_families');root.mkdir(parents=True,exist_ok=True)
candidate=Path('models/experiments/unknown_exposure/classifier.pt');before=model_hash(candidate)
new=Classifier(candidate,candidate.with_name('calibration.json'))
old=Classifier('models/classifier.pt','models/calibration.json')

def family(name):
    if name=='triangle':return [[[-.4,.4],[0,-.4],[.4,.4],[-.4,.4]]]
    if name=='rectangle':return [[[-.4,-.3],[.4,-.3],[.4,.3],[-.4,.3],[-.4,-.3]]]
    if name=='diamond':return [[[0,-.4],[.3,0],[0,.4],[-.3,0],[0,-.4]]]
    if name=='star':
        t=np.arange(6)*4*np.pi/5-np.pi/2
        return [np.column_stack([.4*np.cos(t),.4*np.sin(t)]).tolist()]
    if name=='spiral':
        t=np.linspace(0,5*np.pi,130);radius=np.linspace(.03,.4,len(t))
        return [np.column_stack([radius*np.cos(t),radius*np.sin(t)]).tolist()]
    if name=='parallel_lines':return [[[-.2,-.4],[-.2,.4]],[[.2,-.4],[.2,.4]]]
    if name=='question_mark':
        t=np.linspace(np.pi,0,30);arc=np.column_stack([.25*np.cos(t),-.2-.2*np.sin(t)]).tolist()
        return [arc+[[.06,0],[0,.18]],[[0,.38],[.003,.383]]]
    if name=='double_zigzag':return [[[-.4,-.3],[.4,-.3],[-.4,0],[.4,0],[-.4,.3],[.4,.3]]]
    raise ValueError(name)

names=['triangle','rectangle','diamond','star','spiral','parallel_lines','question_mark','double_zigzag']
samples=[];images=[];raster_hashes=set()
for name in names:
    for index in range(40):
        strokes=family(name)
        angle=rng.uniform(-np.pi,np.pi) if name in ('triangle','rectangle','diamond','star','parallel_lines') else rng.uniform(-.22,.22)
        matrix=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        sx,sy=rng.uniform(.75,1.25,2)
        transformed=[]
        for stroke in strokes:
            p=np.asarray(stroke)*[sx,sy];p=p@matrix.T
            p+=rng.normal(0,.005,p.shape)
            transformed.append(p.tolist())
        image=render(transformed);digest=hashlib.sha256(image.tobytes()).hexdigest()
        assert digest not in raster_hashes;raster_hashes.add(digest)
        samples.append({'family':name,'id':f'{name}-{index}','label':'UNKNOWN','raster_sha256':digest,
            'source':'synthetic_unseen_family_test','used_for_training':False,'used_for_calibration':False})
        images.append(image)
probs={'new':[],'old':[]}
with torch.inference_mode():
    for start in range(0,len(images),32):
        batch=torch.stack([new.transform(im) for im in images[start:start+32]])
        features=new.model.avgpool(new.model.features(batch)).flatten(1)
        for name,classifier in [('new',new),('old',old)]:probs[name].extend(classifier.model.classifier(features).softmax(1).tolist())
counts={name:{'n':0,'new_false_accept':0,'old_false_accept':0} for name in names}
bad=[]
for i,sample in enumerate(samples):
    counts[sample['family']]['n']+=1
    sample['predictions']={}
    for name,classifier in [('new',new),('old',old)]:
        p=probs[name][i];indices=np.argsort(p)[::-1];label=classifier.classes[int(indices[0])]
        accepted=label!='UNKNOWN' and p[indices[0]]>=classifier.calibration['threshold'] and p[indices[0]]-p[indices[1]]>=classifier.calibration['margin']
        sample['predictions'][name]={'raw_label':label,'score':p[indices[0]],'accepted':bool(accepted)}
        counts[sample['family']][name+'_false_accept']+=int(accepted)
        if name=='new' and accepted:bad.append(i)
assert model_hash(candidate)==before
report={'seed':726149,'frozen_checkpoint_sha256':before,'families':counts,'samples':samples,
    'total':len(samples),'new_false_accept':len(bad),'old_false_accept':sum(c['old_false_accept'] for c in counts.values()),
    'scope':'Unseen synthetic family stress test only; not camera/general open-world accuracy',
    'checkpoint_modified':False,'threshold_modified':False}
write_json(root/'report.json',report)
sheet_indices=bad[:24] if bad else [i*40 for i in range(len(names))]
sheet=Image.new('RGB',(4*240,((len(sheet_indices)+3)//4)*260),'#14212a');draw=ImageDraw.Draw(sheet)
for cell,index in enumerate(sheet_indices):
    x=cell%4*240;y=cell//4*260;sheet.paste(images[index].convert('RGB'),(x+8,y))
    r=samples[index];guess=r['predictions']['new'];draw.text((x+8,y+230),f"{r['id']} {guess['raw_label']} {guess['score']:.3f}",fill='white')
sheet.save(root/'examples.png')
print(json.dumps({k:v for k,v in report.items() if k!='samples'},indent=2))
