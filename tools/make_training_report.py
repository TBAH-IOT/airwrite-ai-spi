from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw

from airwrite.data import CLASSES


def confusion_figure(matrix,title,path,classes=CLASSES):
    matrix=np.asarray(matrix)
    fig,ax=plt.subplots(figsize=(6.4,5.3),layout='constrained')
    ax.imshow(matrix,cmap='Blues')
    ax.set_xticks(range(len(classes)),classes,rotation=25)
    ax.set_yticks(range(len(classes)),classes)
    ax.set(xlabel='Predicted class',ylabel='True class',title=title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='white' if matrix[i,j]>matrix.max()*.55 else '#172b43')
    fig.savefig(path,dpi=170);plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reports',default='reports/training')
    p.add_argument('--calibration',default='models/calibration.json')
    p.add_argument('--split-report',default='data/development_splits/split_report.json')
    args=p.parse_args()
    root=Path(args.reports)
    training=json.loads((root/'training_report.json').read_text())
    test=json.loads((root/'test_report.json').read_text())
    predictions=json.loads((root/'test_predictions.json').read_text())
    split=json.loads(Path(args.split_report).read_text())
    calibration=json.loads(Path(args.calibration).read_text())
    comparison=json.loads((root/'four_vs_five_validation.json').read_text())
    history=training['history']
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    epochs=[h['epoch'] for h in history]
    axes[0].plot(epochs,[h['training_loss'] for h in history],'-o',markersize=3,color='#245ee7')
    axes[0].set(xlabel='Epoch',ylabel='Cross-entropy',title='Training loss')
    for source,name,color in [('air','Camera validation','#147c59'),('kaggle','Public validation','#d28024')]:
        axes[1].plot(epochs,[h['validation']['by_source'][source]['accuracy'] for h in history],'-o',label=name,color=color,markersize=3)
    axes[1].axvline(training['best_epoch'],linestyle='--',color='#6b7280',label='Selected checkpoint')
    axes[1].set(xlabel='Epoch',ylabel='Accuracy',ylim=(.5,1.02),title='Validation by source');axes[1].legend(fontsize=8)
    fig.savefig(root/'training_curves.png',dpi=170);plt.close(fig)
    confusion_figure(test['classifier']['confusion_matrix'],'Held-out development test: 580 samples',root/'test_confusion.png')
    camera=np.asarray(test['classifier_by_source']['air']['confusion_matrix'])[:4,:4]
    confusion_figure(camera,'Camera test: 80 known glyphs, same session',root/'air_test_confusion.png',CLASSES[:4])
    fig,ax=plt.subplots(figsize=(6.4,3.8),layout='constrained')
    values=[comparison[k]['operating_point']['by_source']['air']['known_accept_rate']*100 for k in ('four_class','five_class')]
    bars=ax.bar(['4 classes + threshold','5 classes + threshold'],values,color=['#8da4c9','#147c59'],width=.5)
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+2,f'{value:.0f}%',ha='center')
    ax.set(ylim=(0,112),ylabel='Correct camera acceptance (%)',title='Frozen-backbone validation comparison')
    fig.savefig(root/'four_vs_five_validation.png',dpi=170);plt.close(fig)
    threshold,margin=calibration['threshold'],calibration['margin']
    errors=[]
    decision_matrix=np.zeros((5,5),dtype=int)
    for row in predictions['samples']:
        order=np.argsort(row['probabilities'])[::-1]
        guess=CLASSES[int(order[0])]
        accepted=guess!='UNKNOWN' and row['probabilities'][order[0]]>=threshold and row['probabilities'][order[0]]-row['probabilities'][order[1]]>=margin
        decision=guess if accepted else 'UNKNOWN'
        decision_matrix[CLASSES.index(row['label']),CLASSES.index(decision)]+=1
        if decision!=row['label']:
            errors.append({**row,'decision':decision,'accepted':bool(accepted),'score':row['probabilities'][order[0]]})
    confusion_figure(decision_matrix,'Test decisions after threshold/rejection',root/'decision_confusion.png')
    unknown_errors=[row for row in errors if row['label']=='UNKNOWN']
    if unknown_errors:
        sheet=Image.new('RGB',(len(unknown_errors)*145,190),(20,25,35));draw=ImageDraw.Draw(sheet)
        for index,row in enumerate(unknown_errors):
            with Image.open(root/row['image_path']) as image:sheet.paste(image.resize((125,125)).convert('RGB'),(index*145+10,10))
            draw.text((index*145+10,142),f"UNKNOWN -> {row['decision']}",fill='white')
            draw.text((index*145+10,161),f"score {row['score']:.3f}",fill='#a6c1e4')
        sheet.save(root/'unknown_test_errors.png')
    (root/'decision_errors.json').write_text(json.dumps(errors,indent=2)+'\n',encoding='utf-8')
    observations=[h['drawn_source_counts']['air']/sum(h['drawn_source_counts'].values()) for h in history]
    summary={'architecture':'MobileNetV3-Small','parameters':training['parameters'],
        'classes':CLASSES,'dataset':split['splits'],'raw_total':split['raw_samples'],
        'expected_sampling':training['sampling'],'observed_air_share_min':min(observations),'observed_air_share_max':max(observations),
        'training_seconds':training['elapsed_seconds'],'selected_epoch':training['best_epoch'],
        'selected_phase':'head','threshold':threshold,'margin':margin,
        'test_camera_correct':test['command_gate_by_source']['air']['correct_accept'],
        'test_camera_samples':test['command_gate_by_source']['air']['known'],
        'test_overall_accuracy':test['classifier']['accuracy'],
        'test_unknown_false_accept':test['command_gate']['unknown_accept'],
        'test_unknown_samples':test['command_gate']['unknown'],
        'test_unknown_false_accept_rate':test['command_gate']['unknown_false_accept_rate'],
        'test_unknown_target_met':test['command_gate']['unknown_false_accept_rate']<=.02,
        'scope':split['scope'],'limitations':split['limitations'],'checkpoint_sha256':training['checkpoint_sha256']}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('dataset','expected_sampling')},indent=2))


if __name__=='__main__':main()
