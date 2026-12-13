"""Engine 3: a completed finger trajectory becomes a model decision.

Ground truth is accepted only by the separate evaluation store AFTER prediction.
This module has no SPI transport or training-dataset writer.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from datetime import datetime,timezone
from pathlib import Path

from .data import CLASSES
from .images import RENDER_VERSION,render
from .collection.storage import identifier


class DrawingRecognizer:
    def __init__(self,specifications,device='cpu',threads=2,classifier_factory=None):
        if classifier_factory is None:
            import torch
            from .model import Classifier
            torch.set_num_threads(threads)
            classifier_factory=lambda spec:Classifier(spec['checkpoint'],spec['calibration'],device)
        self.models=OrderedDict()
        self.cache=OrderedDict()
        self.lock=threading.RLock()
        for spec in specifications:
            identifier(spec['id'],'model ID')
            if spec['id'] in self.models:raise ValueError('Repeated model ID')
            classifier=classifier_factory(spec)
            self.models[spec['id']]={'spec':dict(spec),'classifier':classifier}
        if not self.models:raise ValueError('At least one classifier is required')

    def descriptions(self):
        return [{'id':key,'name':entry['spec']['name'],
                 'description':entry['spec'].get('description',''),
                 'threshold':entry['classifier'].calibration['threshold'],
                 'margin':entry['classifier'].calibration['margin'],
                 'checkpoint_sha256':entry['classifier'].calibration['checkpoint_sha256']}
                for key,entry in self.models.items()]

    def recognize(self,drawing):
        image=render(drawing.strokes)
        fingerprint=hashlib.sha256(image.tobytes()).hexdigest()
        with self.lock:
            if drawing.sample_id in self.cache:
                previous=self.cache[drawing.sample_id]
                if previous['glyph_raster_sha256']!=fingerprint:
                    raise ValueError('A sample ID cannot be reused for different glyphs')
                return json.loads(json.dumps(previous))
            results={}
            for key,entry in self.models.items():
                classifier=entry['classifier']
                if drawing.quality_ok:
                    start=time.perf_counter()
                    result=classifier.predict(image,include_probabilities=True)
                    result['latency_ms']=(time.perf_counter()-start)*1000
                    if result['label'] not in CLASSES:raise ValueError('Unexpected model class')
                    if not all(math.isfinite(result[n]) for n in ('score','margin')):
                        raise ValueError('Non-finite classifier output')
                    if result['label']=='UNKNOWN':reason='unknown_class'
                    elif result['score']<classifier.calibration['threshold']:reason='low_score'
                    elif result['margin']<classifier.calibration['margin']:reason='close_scores'
                    elif not result['accepted']:reason=result.get('rejection_reason') or 'novelty_rejected'
                    else:reason=None
                    result['accepted']=bool(result['accepted'] and reason is None)
                else:
                    result={'label':None,'score':None,'margin':None,'accepted':False,
                            'probabilities':{},'latency_ms':0.0}
                    reason='quality_rejected'
                result.update({'model_name':entry['spec']['name'],'rejection_reason':reason,
                    'decision_label':result['label'] if result['accepted'] else 'UNKNOWN',
                    'command_candidate':result['label'] if result['accepted'] else None,
                    'threshold':classifier.calibration['threshold'],
                    'required_margin':classifier.calibration['margin'],
                    'checkpoint_sha256':classifier.calibration['checkpoint_sha256']})
                results[key]=result
            event={'sample_id':drawing.sample_id,'quality_ok':drawing.quality_ok,
                'quality_reasons':list(drawing.quality_reasons),'quality':dict(drawing.quality),
                'glyph_raster_sha256':fingerprint,'models':results,'ground_truth':None}
            self.cache[drawing.sample_id]=event
            if len(self.cache)>128:self.cache.popitem(last=False)
            return json.loads(json.dumps(event))


class LiveEvaluationStore:
    SCHEMA='airwrite-live-eval-v1'

    def __init__(self,root):
        self.root=Path(root)
        self.lock=threading.RLock()

    def _path(self,sample_id):
        if str(uuid.UUID(sample_id))!=sample_id:raise ValueError('Invalid sample ID')
        return self.root/f'{sample_id}.json'

    @staticmethod
    def _atomic(path,payload):
        temp=path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
        try:
            with temp.open('xb') as stream:
                stream.write(payload);stream.flush();os.fsync(stream.fileno())
            os.replace(temp,path)
        finally:temp.unlink(missing_ok=True)

    def record(self,drawing,prediction,writer,session):
        identifier(writer,'writer');identifier(session,'session')
        if drawing.sample_id!=prediction['sample_id']:raise ValueError('Prediction/sample mismatch')
        with self.lock:
            self.root.mkdir(parents=True,exist_ok=True)
            path=self._path(drawing.sample_id)
            if path.exists():
                existing=json.loads(path.read_text(encoding='utf-8'))
                if existing['writer']!=writer or existing['session']!=session:
                    raise ValueError('Live sample belongs to another writer/session')
                if existing['prediction']['glyph_raster_sha256']!=prediction['glyph_raster_sha256']:
                    raise ValueError('Conflicting live sample ID')
                return existing
            buffer=io.BytesIO();render(drawing.strokes).save(buffer,format='PNG')
            image_bytes=buffer.getvalue()
            record={'schema_version':self.SCHEMA,'id':drawing.sample_id,'source':'camera_live_evaluation',
                'split':'live-eval','training_eligible':False,'writer':writer,'session':session,
                'created_at_utc':datetime.now(timezone.utc).isoformat(),'render_version':RENDER_VERSION,
                'prediction':json.loads(json.dumps(prediction)),'ground_truth':None,
                'frame_size':drawing.frame_size,'duration':drawing.duration,
                'strokes':drawing.strokes,'raw_strokes_x_y_t':drawing.raw_strokes,
                'image':{'file':f'{drawing.sample_id}.png','sha256':hashlib.sha256(image_bytes).hexdigest()}}
            record=json.loads(json.dumps(record,allow_nan=False))
            image_path=path.with_suffix('.png')
            if image_path.exists():raise ValueError('Orphan live image exists; use a new sample ID')
            self._atomic(image_path,image_bytes)
            try:self._atomic(path,(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
            except Exception:
                image_path.unlink(missing_ok=True)
                raise
            return record

    def feedback(self,sample_id,truth,writer,session):
        if truth not in CLASSES:raise ValueError('Nhãn thật không hợp lệ.')
        with self.lock:
            path=self._path(sample_id)
            row=json.loads(path.read_text(encoding='utf-8'))
            if row['writer']!=writer or row['session']!=session:raise ValueError('Mẫu thuộc phiên khác.')
            row['ground_truth']=truth
            row['prediction']['ground_truth']=truth
            row['feedback_at_utc']=datetime.now(timezone.utc).isoformat()
            self._atomic(path,(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
            return row

    def records(self,writer,session):
        with self.lock:
            rows=[]
            for path in self.root.glob('*.json'):
                row=json.loads(path.read_text(encoding='utf-8'))
                if row.get('schema_version')==self.SCHEMA and row['writer']==writer and row['session']==session:
                    rows.append(row)
            return sorted(rows,key=lambda r:r['created_at_utc'])

    def summary(self,writer,session,model_ids):
        rows=self.records(writer,session)
        metrics={key:{'labelled':0,'raw_evaluated':0,'raw_correct':0,'decision_correct':0,
                      'known_total':0,'known_correct_accept':0,'known_wrong_accept':0,'known_reject':0,
                      'unknown_total':0,'unknown_false_accept':0,'quality_rejected':0} for key in model_ids}
        for row in rows:
            truth=row.get('ground_truth')
            if truth is None:continue
            for key,result in row['prediction']['models'].items():
                if key not in metrics:continue
                m=metrics[key];m['labelled']+=1
                if result['label'] is not None:
                    m['raw_evaluated']+=1;m['raw_correct']+=int(result['label']==truth)
                if not row['prediction']['quality_ok']:m['quality_rejected']+=1
                if truth=='UNKNOWN':
                    m['unknown_total']+=1;m['unknown_false_accept']+=int(result['accepted'])
                    m['decision_correct']+=int(not result['accepted'])
                else:
                    m['known_total']+=1
                    correct=result['accepted'] and result['label']==truth
                    m['known_correct_accept']+=int(correct)
                    m['known_wrong_accept']+=int(result['accepted'] and result['label']!=truth)
                    m['known_reject']+=int(not result['accepted'])
                    m['decision_correct']+=int(correct)
        for m in metrics.values():
            m['raw_accuracy']=m['raw_correct']/m['raw_evaluated'] if m['raw_evaluated'] else None
            m['decision_accuracy']=m['decision_correct']/m['labelled'] if m['labelled'] else None
            m['unknown_false_accept_rate']=m['unknown_false_accept']/m['unknown_total'] if m['unknown_total'] else None
        return {'trials':len(rows),'labelled_trials':sum(r['ground_truth'] is not None for r in rows),
                'by_model':metrics,'history':[{'id':r['id'],'created_at_utc':r['created_at_utc'],
                    'truth':r['ground_truth'],'models':{key:{'label':m['label'],'accepted':m['accepted'],
                        'decision_label':m.get('decision_label',m['label'] if m['accepted'] else 'UNKNOWN')}
                    for key,m in r['prediction']['models'].items()}} for r in rows[-12:]][::-1]}

    def export_zip(self,writer,session):
        rows=self.records(writer,session)
        if not rows:raise ValueError('Chưa có lần thử nào để xuất.')
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as zipped:
            for row in rows:
                path=self._path(row['id'])
                for file in (path,path.with_suffix('.png')):zipped.writestr(file.name,file.read_bytes())
            zipped.writestr('README.txt','Camera live evaluation only. training_eligible=false. Do not merge into the finalized train/validation/test dataset.\n')
        return stream.getvalue()
