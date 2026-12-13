import copy
import json
import time
import uuid
from pathlib import Path

import pytest

from airwrite.collection.core import Drawing,Observation
from airwrite.protocol import DryTransport,load_config
from airwrite.recognition_web import RecognitionWeb
from airwrite.spi_engine import SpiEngine

ROOT=Path(__file__).resolve().parents[1]


class Recognizer:
    def __init__(self):self.accepted=True;self.calls=0
    def descriptions(self):return [{'id':'main'},{'id':'comparison'}]
    def recognize(self,drawing):
        self.calls+=1
        result={'label':'S','accepted':self.accepted,'score':.99,'margin':.98,
                'decision_label':'S' if self.accepted else 'UNKNOWN',
                'command_candidate':'S' if self.accepted else None}
        return {'sample_id':drawing.sample_id,'quality_ok':True,'models':{
            'main':result,'comparison':{**result,'label':'T','decision_label':'T','command_candidate':'T','accepted':True}}}


class Detector:
    def close(self):pass


def setup(tmp_path):
    bus=DryTransport(verbose=False)
    spi=SpiEngine(load_config(ROOT/'config/reference.json'),bus,tmp_path/'spi.db','main',background=False)
    recognizer=Recognizer()
    engine=RecognitionWeb(json.loads((ROOT/'config/collection.json').read_text()),recognizer,
        tmp_path/'eval',primary_model='main',detector=Detector(),training_directory=tmp_path/'raw',spi_engine=spi)
    return engine,bus,spi,recognizer


def completed_frame(self,payload):
    now=time.monotonic()
    self.recorder.latest=Observation(self.frame_id+1,now,now,(640,480),'A',(.3,.3))
    if self.recorder.pending is None:
        self.recorder.pending=Drawing(str(uuid.uuid4()),'A',(640,480),1.,(((.1,.1),(.2,.4)),),
            (((.1,.1,0.),(.2,.4,1.)),),{'point_count':20,'stroke_count':1,'duration_ms':1000},True,(),0)
    self.recorder.state='REVIEW'


def test_web_predicts_dispatches_primary_once_and_feedback_does_not_dispatch(tmp_path,monkeypatch):
    engine,bus,spi,recognizer=setup(tmp_path)
    monkeypatch.setattr('airwrite.collection.web.CollectorWeb.frame',completed_frame)
    try:
        result=engine.frame({})
        assert result['spi']['last_decision']['outcome']=='simulated'
        assert bus.sent==[b'\0\0',bytes.fromhex('E034')]
        for _ in range(4):engine.frame({});engine.state()
        assert recognizer.calls==1 and len(bus.sent)==2
        engine.action({'client_id':'client1','action':'feedback','sample_id':result['sample_id'],'truth':'T'})
        assert len(bus.sent)==2
        engine.action({'client_id':'client1','action':'release'})
        assert bus.sent[-1]==b'\0\0' and not spi.status()['context_valid']
    finally:engine.close()


def test_web_never_dispatches_comparison_when_primary_rejects(tmp_path,monkeypatch):
    engine,bus,spi,recognizer=setup(tmp_path);recognizer.accepted=False
    monkeypatch.setattr('airwrite.collection.web.CollectorWeb.frame',completed_frame)
    try:
        state=engine.frame({})
        assert state['spi']['last_decision']['reason']=='model_rejected'
        assert bus.sent==[b'\0\0']
    finally:engine.close()


def test_v_cancels_and_stops_in_review(tmp_path,monkeypatch):
    engine,bus,spi,_=setup(tmp_path)
    monkeypatch.setattr('airwrite.collection.web.CollectorWeb.frame',completed_frame)
    try:
        engine.frame({});engine.controls.event='cancelled_review'
        engine.recorder.cancel();engine._sync_spi_context();engine._complete()
        assert bus.sent[-1]==b'\0\0' and not spi.status()['context_valid']
        assert engine.prediction is None
    finally:engine.close()


def test_web_rejects_physical_or_mismatched_primary_engine_before_setup(tmp_path):
    class Fake:
        mode='spi';primary_model='main'
    with pytest.raises(ValueError,match='dry-run'):
        RecognitionWeb({},None,tmp_path,primary_model='main',spi_engine=Fake())
    Fake.mode='dry_run';Fake.primary_model='comparison'
    with pytest.raises(ValueError,match='primary'):
        RecognitionWeb({},None,tmp_path,primary_model='main',spi_engine=Fake())
