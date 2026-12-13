"""Validation-only head ablation. Both models use the SAME frozen ImageNet features.
This is not a claim about all possible four/five-class end-to-end training recipes.
"""
import argparse
import json
from pathlib import Path

from airwrite.data import CLASSES,metrics,read_manifest
from airwrite.model import build_model
from airwrite.training import balanced_source_weights
from airwrite.calibrate import select_operating_point


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='data/development_splits/train.jsonl')
    p.add_argument('--val',default='data/development_splits/val.jsonl')
    p.add_argument('--cache-dir',required=True)
    p.add_argument('--head-reference',required=True)
    p.add_argument('--output',default='reports/training/four_vs_five_validation.json')
    a=p.parse_args()
    import torch
    from torch.utils.data import TensorDataset,DataLoader,WeightedRandomSampler
    torch.set_num_threads(2);torch.manual_seed(42)
    train,val=read_manifest(a.train),read_manifest(a.val)
    cached=torch.load(Path(a.cache_dir)/'train_features.pt',weights_only=True)
    heldout=torch.load(Path(a.cache_dir)/'val_features.pt',weights_only=True)
    features,labels=cached['features'],cached['labels']
    expanded=train*(len(labels)//len(train))
    weights=balanced_source_weights(expanded,.7)
    known=[i for i,label in enumerate(labels.tolist()) if label<4]
    dataset=TensorDataset(features[known],labels[known])
    sampler=WeightedRandomSampler([weights[i] for i in known],len(train),replacement=True)
    loader=DataLoader(dataset,batch_size=256,sampler=sampler)
    four=build_model(4,pretrained=True)
    optimizer=torch.optim.AdamW(four.classifier.parameters(),lr=.001,weight_decay=.0001)
    best_score=-1;best_state=None;stale=0;history=[]

    def probabilities(model):
        model.classifier.eval();values=[]
        with torch.inference_mode():
            for batch in heldout['features'].split(256):values.extend(model.classifier(batch).softmax(1).tolist())
        return values

    for epoch in range(1,17):
        four.classifier.train()
        for x,y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(four.classifier(x),y)
            loss.backward();optimizer.step()
        probs=probabilities(four)
        score=0
        for source,weight in (('air',.7),('kaggle',.3)):
            selected=[i for i,r in enumerate(val) if r['source']==source and r['label']!='UNKNOWN']
            truth=[CLASSES.index(val[i]['label']) for i in selected]
            predicted=[max(range(4),key=lambda k:probs[i][k]) for i in selected]
            score+=weight*metrics(truth,predicted)['macro_f1_present_classes']
        history.append({'epoch':epoch,'known_validation_score':score})
        print(f'four-class frozen head epoch={epoch} val_known_score={score:.4f}',flush=True)
        if score>best_score+1e-5:
            best_score=score;stale=0
            best_state={k:v.detach().clone() for k,v in four.classifier.state_dict().items()}
        else:stale+=1
        if stale>=3:break
    four.classifier.load_state_dict(best_state)
    reference=torch.load(a.head_reference,map_location='cpu',weights_only=True)
    if reference['phase']!='head':raise ValueError('Five-class reference must also use frozen features')
    five=build_model(5);five.load_state_dict(reference['state_dict'])

    def result(model,classes):
        samples=[{'id':row['id'],'label':row['label'],'source':row['source'],'probabilities':probs}
                 for row,probs in zip(val,probabilities(model))]
        try:
            operating=select_operating_point(samples,.02,.01,classes)
            return {'classes':classes,'operating_point':operating,'feasible':True}
        except ValueError as error:
            return {'classes':classes,'feasible':False,'reason':str(error)}

    report={'protocol':'validation-only frozen-backbone head ablation; same cached pretrained features',
            'four_class':result(four,CLASSES[:4]),'five_class':result(five,CLASSES),
            'four_class_history':history,'test_used':False,
            'limitations':['Different class counts use different supervised objectives.',
                'This comparison uses frozen ImageNet features, not two end-to-end finetuning runs.',
                'Air has four known classes from the same writer/session; UNKNOWN examples here are Kaggle only.']}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='four_class_history'},indent=2),flush=True)


if __name__=='__main__':main()
