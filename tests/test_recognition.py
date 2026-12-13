import io
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from airwrite.collection.core import Drawing,Observation
from airwrite.collection.web import make_server
from airwrite.recognition import DrawingRecognizer,LiveEvaluationStore
from airwrite.recognition_web import RecognitionWeb,ASSETS

ROOT=Path(__file__).resolve().parents[1]


class FakeClassifier:
    def __init__(self,label='S',score=.95,margin=.8):
        self.label,self.score,self.margin=label,score,margin
        self.calibration={'threshold':.67,'margin':.3,'checkpoint_sha256':'fake-model-hash'}
        self.calls=0

    def predict(self,image,include_probabilities=False):
        assert image.mode=='L' and image.size==(224,224)
        self.calls+=1
        return {'label':self.label,'score':self.score,'margin':self.margin,'accepted':True,
                'probabilities':{c:self.score if c==self.label else (1-self.score)/4
                                 for c in ['S','G','R','T','UNKNOWN']}}


def make_recognizer(classifier=None):
    classifier=classifier or FakeClassifier()
    return DrawingRecognizer([{'id':'full','name':'Model đầy đủ'},
                              {'id':'small','name':'Model nhỏ'}],
                             classifier_factory=lambda spec:classifier),classifier


def drawing():
    strokes=(((.2,.2),(.3,.4),(.5,.6)),)
    return Drawing(str(uuid.uuid4()),'personA',(640,480),1.,strokes,
        (((.2,.2,0.),(.3,.4,.5),(.5,.6,1.)),),
        {'point_count':20,'stroke_count':1,'duration_ms':1000},True,(),0)


@pytest.mark.parametrize('label,score,margin,reason',[
    ('S',.95,.8,None),('UNKNOWN',.95,.8,'unknown_class'),
    ('G',.6,.4,'low_score'),('R',.8,.2,'close_scores')])
def test_same_glyph_two_models_and_rejection(label,score,margin,reason):
    recognizer,classifier=make_recognizer(FakeClassifier(label,score,margin))
    result=recognizer.recognize(drawing())
    assert classifier.calls==2
    assert result['ground_truth'] is None
    assert result['models']['full']['rejection_reason']==reason
    assert result['models']['full']['accepted']==(reason is None)
    assert result['models']['full']['decision_label']==(label if reason is None else 'UNKNOWN')
    assert result['models']['full']['command_candidate']==(label if reason is None else None)
    assert result['models']['small']['label']==label


def test_quality_gate_and_cache_do_not_repeat_inference():
    recognizer,classifier=make_recognizer();sample=drawing()
    result=recognizer.recognize(sample);result['ground_truth']='R'
    assert recognizer.recognize(sample)['ground_truth'] is None
    assert classifier.calls==2
    with pytest.raises(ValueError,match='reused'):
        recognizer.recognize(replace(sample,strokes=(((.1,.1),(.2,.5)),)))
    bad=replace(drawing(),quality_ok=False,quality_reasons=('too_short',))
    assert not recognizer.recognize(bad)['models']['full']['accepted']
    assert classifier.calls==2


def test_live_feedback_is_separate_idempotent_and_revision_counts_once(tmp_path):
    recognizer,_=make_recognizer();store=LiveEvaluationStore(tmp_path/'live')
    sample=drawing();prediction=recognizer.recognize(sample)
    first=store.record(sample,prediction,'writer1','live01')
    assert store.record(sample,prediction,'writer1','live01')==first
    assert first['training_eligible'] is False and first['split']=='live-eval'
    assert store.summary('writer1','live01',['full'])['by_model']['full']['decision_accuracy'] is None
    store.feedback(sample.sample_id,'S','writer1','live01')
    m=store.summary('writer1','live01',['full'])['by_model']['full']
    assert m['decision_accuracy']==1 and m['unknown_false_accept_rate'] is None
    store.feedback(sample.sample_id,'UNKNOWN','writer1','live01')
    summary=store.summary('writer1','live01',['full']);m=summary['by_model']['full']
    assert summary['trials']==summary['labelled_trials']==1
    assert m['decision_accuracy']==0 and m['unknown_false_accept_rate']==1
    with pytest.raises(ValueError):store.feedback(sample.sample_id,'T','writer2','live01')
    with zipfile.ZipFile(io.BytesIO(store.export_zip('writer1','live01'))) as zipped:
        assert zipped.testzip() is None
        assert len(zipped.namelist())==3
        row=json.loads(zipped.read(sample.sample_id+'.json'))
        assert row['ground_truth']=='UNKNOWN'
        assert row['prediction']['models']==prediction['models']


class EmptyDetector:
    def detect(self,*args):return []
    def close(self):pass


def web_engine(tmp_path):
    config=json.loads((ROOT/'config/collection.json').read_text())
    recognizer,classifier=make_recognizer()
    engine=RecognitionWeb(config,recognizer,tmp_path/'live',detector=EmptyDetector(),
                          training_directory=tmp_path/'untouched-training')
    return engine,classifier


def finish_new_drawing(engine):
    t=time.monotonic()-.65
    r=engine.recorder
    r.observe(Observation(1,t,t,(640,480),'writer1',(.3,.3)))
    assert r.start(t)
    for i in range(1,21):
        now=t+i*.03
        r.observe(Observation(i+1,now,now,(640,480),'writer1',(.3+i*.01,.3+i*.004)))
    assert engine.recorder.finish() is not None
    engine._complete()
    return engine.state()


def test_live_web_finish_predicts_once_truth_afterward_and_no_training_save(tmp_path):
    engine,classifier=web_engine(tmp_path)
    result=finish_new_drawing(engine)
    assert result['state']=='REVIEW' and result['prediction']['ground_truth'] is None
    assert classifier.calls==2
    before=result['prediction']['models'].copy()
    for _ in range(3):assert engine.state()['prediction']['models']==before
    result=engine.action({'client_id':'client1','action':'feedback',
                         'sample_id':result['sample_id'],'truth':'G'})
    assert result['prediction']['models']==before and classifier.calls==2
    assert result['live_summary']['by_model']['full']['known_wrong_accept']==1
    with pytest.raises(ValueError):engine.action({'client_id':'client1','action':'save'})
    with pytest.raises(ValueError):engine.action({'client_id':'client1','action':'label','label':'G'})
    engine.action({'client_id':'client1','action':'release'})
    assert engine.state()['prediction']['ground_truth']=='G'
    with pytest.raises(ValueError):engine.action({'client_id':'client1','action':'next'})
    engine.recorder.cancel();engine._complete()
    assert engine.state()['prediction'] is None
    assert not (tmp_path/'untouched-training').exists()


def test_gesture_completion_is_also_recognized(tmp_path,monkeypatch):
    engine,classifier=web_engine(tmp_path)
    sample=drawing()
    def completed_frame(self,payload):
        self.recorder.pending=sample;self.recorder.state='REVIEW'
        return self.state()
    monkeypatch.setattr('airwrite.collection.web.CollectorWeb.frame',completed_frame)
    assert engine.frame({})['prediction']['sample_id']==sample.sample_id
    assert engine.frame({})['prediction']['sample_id']==sample.sample_id
    assert classifier.calls==2


def test_http_recognition_assets_export_and_feedback_guard(tmp_path):
    engine,_=web_engine(tmp_path);finish_new_drawing(engine)
    server=make_server(engine,0,ASSETS)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    base=f'http://127.0.0.1:{server.server_port}'
    try:
        with urllib.request.urlopen(base) as response:
            assert 'Viết mới. Nhận dạng thật.' in response.read().decode()
        with urllib.request.urlopen(base+'/api/status') as response:state=json.load(response)
        assert state['app']=='airwrite-recognition' and state['spi_enabled'] is False
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(base+'/api/export')
        assert error.value.code==403
        request=urllib.request.Request(base+'/api/export',headers={'X-Airwrite-Key':state['api_key']})
        with urllib.request.urlopen(request) as response:
            assert response.headers['Content-Type']=='application/zip'
            with zipfile.ZipFile(io.BytesIO(response.read())) as zipped:assert zipped.testzip() is None
        for path in ('/app.js','/style.css'):
            with urllib.request.urlopen(base+path) as response:assert response.status==200
    finally:server.shutdown();server.server_close();thread.join(timeout=2)
