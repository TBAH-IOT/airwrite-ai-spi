import base64
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from airwrite.collection.core import DrawingRecorder,Observation
from airwrite.handsfree import HandsFreeControls
from airwrite.vision import Hand,gesture
from test_recognition import web_engine

ROOT=Path(__file__).resolve().parents[1]


class Sequence:
    def __init__(self):
        config=json.loads((ROOT/'config/collection.json').read_text())
        self.r=DrawingRecorder(config['recorder'],bridge_gap_ms=240,bridge_distance=.10)
        self.c=HandsFreeControls()
        self.now=0.;self.frame=0;self.events=[];self.feedback=[]

    def feed(self,pose,count=1,point=(.4,.4),step=.1,**changes):
        for _ in range(count):
            self.now+=step;self.frame+=1
            p=point(self.frame) if callable(point) else point
            obs=Observation(self.frame,self.now,self.now,(640,480),'writer',p,gesture=pose,**changes)
            self.c.observe(self.r,obs)
            if self.c.event:self.events.append(self.c.event)
            truth=self.c.consume_feedback()
            if truth:self.feedback.append(truth)

    def start(self):
        self.feed('OPEN',6);self.feed('DRAW',6)
        assert self.r.state=='DRAWING'

    def finish(self):
        self.start();self.feed('DRAW',20,lambda i:(.4+i*.004,.4+i*.002))
        self.feed('FINISH',8)
        assert self.r.state=='REVIEW' and self.r.pending.quality_ok


def test_full_gesture_cycle_and_next_without_keys():
    s=Sequence();s.finish();sample=s.r.pending
    s.feed('FINISH',30)
    assert s.r.pending is sample and s.events.count('finished')==1
    s.feed('OPEN',11)
    assert s.r.state=='READY' and s.c.armed
    s.feed('DRAW',6)
    assert s.r.state=='DRAWING' and s.events.count('started')==2


def test_non_drawing_poses_never_add_transition_tails_and_v_cancels():
    s=Sequence();s.start();s.feed('DRAW',15,lambda i:(.3+i*.004,.3))
    before=sum(map(len,s.r.strokes))
    s.feed('PEN_UP',5,point=(1.1,.7));s.feed('OTHER',3,point=(.9,.8))
    assert s.r.state=='PEN_UP' and sum(map(len,s.r.strokes))==before
    s.feed('DRAW',1,point=(1.,.7))
    assert sum(map(len,s.r.strokes))==before
    s.feed('DRAW',3,point=(1.,.7))
    assert len(s.r.strokes)==2
    s.feed('CANCEL',9)
    assert s.r.state=='READY' and not s.r.strokes and not s.c.armed
    assert s.events.count('cancelled')==1


@pytest.mark.parametrize('failure',['gap','missing','stale','unauthorized','owner'])
def test_holds_require_continuous_valid_observations(failure):
    s=Sequence();s.feed('OPEN',3)
    if failure=='gap':s.feed('OPEN',1,step=.4)
    elif failure=='missing':s.feed('MISSING',1,point=None,owner_verified=False)
    elif failure=='unauthorized':s.feed('OPEN',1,authorized=False)
    elif failure=='owner':s.feed('OPEN',1,owner_verified=False)
    else:
        s.now+=.1;s.frame+=1
        s.c.observe(s.r,Observation(s.frame,s.now-1,s.now,(640,480),'writer',(.4,.4),gesture='OPEN'))
    s.feed('OPEN',2)
    assert not s.c.armed
    s.feed('DRAW',6)
    assert s.r.state=='READY'


def test_truth_is_explicit_stable_hover_only_and_does_not_redraw():
    s=Sequence();s.finish();sample=s.r.pending
    s.feed('DRAW',3,point=(.4,.88))
    assert not s.feedback # review minimum dwell has not elapsed
    s.feed('FINISH',16)
    s.feed('DRAW',3,point=(.4,.88));s.feed('DRAW',4,point=(.66,.88))
    assert not s.feedback # changing cells restarts dwell
    s.feed('DRAW',13,point=(.4,.88))
    s.feed('DRAW',20,point=(.4,.88))
    assert s.feedback==['G']
    assert s.r.pending is sample and s.r.strokes==[list(stroke) for stroke in sample.strokes]
    s.feed('DRAW',13,point=(1.2,.88))
    assert s.feedback==['G','UNKNOWN']


def test_review_actions_reject_a_different_owner():
    s=Sequence();s.finish();sample=s.r.pending
    for i in range(30):
        s.now+=.1;s.frame+=1
        s.c.observe(s.r,Observation(s.frame,s.now,s.now,(640,480),'someone-else',(.4,.88),gesture='OPEN'))
    assert s.r.pending is sample and not s.c.armed and s.c.consume_feedback() is None


def pose_hand(extended,thumb_near_index=False):
    p=np.zeros((21,2));p[0]=(.5,.9)
    for i,mcp in enumerate((5,9,13,17)):
        x=.32+i*.12;p[mcp]=(x,.6)
        p[mcp+1]=(x,.48)
        p[mcp+2]=(x,.36) if extended[i] else (x+.06,.48)
        p[mcp+3]=(x,.24) if extended[i] else (x+.03,.64)
    p[4]=p[8]+(.01,0) if thumb_near_index else (.1,.65)
    return Hand(p,'Left',1.)


@pytest.mark.parametrize('extended,pinch,expected',[
    ([False]*4,True,'FINISH'),([False,True,True,True],True,'PEN_UP'),
    ([True,False,False,False],False,'DRAW'),([True,True,False,False],False,'CANCEL'),
    ([True]*4,False,'OPEN')])
def test_geometric_poses_and_fist_pinch_precedence(extended,pinch,expected):
    assert gesture(pose_hand(extended,pinch))==expected


def test_camera_frames_keep_processing_during_review_and_hover_labels(tmp_path,monkeypatch):
    engine,classifier=web_engine(tmp_path)
    clock=[10.];pose=['OPEN'];point=[(.5,.4)];calls=[0]
    def detect(*args):
        calls[0]+=1
        hand=pose_hand([True]*4);hand.points[8]=point[0]
        return [hand]
    engine.detector.detect=detect
    monkeypatch.setattr('airwrite.collection.web.gesture',lambda *args:pose[0])
    monkeypatch.setattr('airwrite.collection.web.time',SimpleNamespace(monotonic=lambda:clock[0],time=time.time))
    buffer=io.BytesIO();Image.new('RGB',(640,480)).save(buffer,format='JPEG')
    image=base64.b64encode(buffer.getvalue()).decode()
    def feed(g,n,p=None):
        pose[0]=g
        if p:point[0]=p
        for i in range(n):
            clock[0]+=.1
            if g=='DRAW' and p is None:point[0]=(.4+i*.006,.4+i*.003)
            result=engine.frame({'client_id':'test-camera','image':image,'captured_ms':time.time()*1000})
        return result
    assert engine.state()['hands_free'] and engine.mode=='gesture'
    feed('OPEN',6);feed('DRAW',25)
    result=feed('FINISH',8)
    assert result['prediction'] and classifier.calls==2
    frozen=result['prediction']['models']
    feed('FINISH',16)
    result=feed('DRAW',15,(.3,.88)) # x=.3 of frame width => G cell
    assert result['prediction']['ground_truth']=='G'
    assert result['prediction']['models']==frozen and classifier.calls==2
    assert result['live_summary']['labelled_trials']==1
    result=feed('OPEN',12)
    assert result['state']=='READY' and result['prediction'] is None
    assert calls[0]>75 and result['gesture_control']['armed']
    for action in ('start','finish','pen','discard','next'):
        with pytest.raises(ValueError):engine.action({'client_id':'test-camera','action':action})


def test_no_manual_writing_buttons_or_keyboard_handler_in_ui():
    html=(ROOT/'airwrite/recognition_assets/index.html').read_text(encoding='utf-8')
    script=(ROOT/'airwrite/recognition_assets/app.js').read_text(encoding='utf-8')
    for name in ('startButton','finishButton','discardButton','nextButton','applyProfile'):
        assert name not in html and name not in script
    assert 'keydown' not in script and 'await enableCamera()' in script
