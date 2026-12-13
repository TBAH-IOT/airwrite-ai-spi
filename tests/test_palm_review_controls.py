import base64
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from airwrite.vision import Hand,gesture
from test_handsfree import Sequence,pose_hand
from test_recognition import web_engine

FIXTURES=json.loads((Path(__file__).parent/'fixtures/reported_hand_poses.json').read_text())['cases']


def from_case(case):
    return Hand(np.array(case['points']),case['side'],case['score'],np.array(case['world_points']))


@pytest.mark.parametrize('case',FIXTURES,ids=lambda c:c['name'])
def test_supplied_hand_poses(case):
    assert gesture(from_case(case),case['aspect'])==case['expected']


@pytest.mark.parametrize('bend_degrees',[4,8,12])
def test_open_palm_stays_open_with_small_world_joint_bending(bend_degrees):
    case=next(c for c in FIXTURES if c['name']=='open');hand=from_case(case)
    p=hand.world_points
    # Slight bend of middle/pinky, preserving all bone lengths. Their observed
    # world PIP angles lie just above the old hard 150-degree boundary.
    for m in (9,17):
        u=p[m]-p[m+1];v=p[m+2]-p[m+1]
        axis=np.cross(v,u);axis/=np.linalg.norm(axis)
        angle=np.deg2rad(bend_degrees)
        for j in (m+2,m+3):
            q=p[j]-p[m+1]
            p[j]=p[m+1]+q*np.cos(angle)+np.cross(axis,q)*np.sin(angle)+axis*np.dot(axis,q)*(1-np.cos(angle))
    assert gesture(hand,case['aspect'])=='OPEN'


def test_pinch_wins_over_open_finger_evidence():
    assert gesture(pose_hand([True]*4,thumb_near_index=True))=='PEN_UP'
    assert gesture(pose_hand([False]*4,thumb_near_index=True))=='FINISH'


@pytest.mark.parametrize('index_middle_straight',[False,True])
def test_uncertain_extended_fingers_are_not_mistaken_for_fist_or_v(index_middle_straight):
    hand=pose_hand([index_middle_straight,index_middle_straight,False,False])
    indices=(13,17) if index_middle_straight else (5,9,13,17)
    for m in indices:
        x=hand.points[m,0]
        hand.points[m+1]=(x,.48);hand.points[m+2]=(x+.08,.44);hand.points[m+3]=(x+.15,.42)
    assert gesture(hand)=='OTHER'


def test_review_v_discards_current_view_before_minimum_next_delay():
    s=Sequence();s.finish();sample_id=s.r.pending.sample_id
    s.feed('CANCEL',9,step=.1)
    assert s.r.state=='READY' and s.r.pending is None and not s.r.strokes
    assert s.events.count('cancelled_review')==1 and not s.c.armed
    assert 'bỏ chữ đang xem' in s.c.hint or 'Chưa có chữ' in s.c.hint
    s.feed('CANCEL',10)
    assert s.events.count('cancelled_review')==1 and sample_id


def test_open_can_go_next_without_extra_review_cooldown():
    s=Sequence();s.finish();finished_at=s.c.review_at
    s.feed('OPEN',10,step=.1)
    assert s.r.state=='READY' and s.events.count('next')==1
    assert s.now-finished_at<1.2


@pytest.mark.parametrize('pose,event',[('OPEN','next'),('CANCEL','cancelled_review')])
def test_review_control_dwell_tolerates_short_other_but_requires_fresh_confirmation(pose,event):
    s=Sequence();s.finish();s.feed('FINISH',15)
    n=8 if pose=='OPEN' else 7
    s.feed(pose,n,step=.1)
    assert s.r.state=='REVIEW'
    s.feed('OTHER',1,step=.1)
    assert s.r.state=='REVIEW' # no action is fired on the unclassified frame
    s.feed(pose,1,step=.1)
    assert s.r.state=='READY' and s.events.count(event)==1


def test_real_pose_switch_resets_review_hold_instead_of_triggering_old_pose():
    s=Sequence();s.finish();s.feed('FINISH',15)
    s.feed('OPEN',7,step=.1);s.feed('CANCEL',2,step=.1)
    assert s.r.state=='REVIEW'
    s.feed('OTHER',4,step=.1);s.feed('CANCEL',2,step=.1)
    assert s.r.state=='REVIEW'


def test_background_throttled_frames_explain_why_hold_cannot_complete():
    s=Sequence();s.finish();s.feed('OPEN',5,step=1.)
    assert s.r.state=='REVIEW' and not s.c.status()['cadence_ok']
    assert 'chậm' in s.c.hint
    s.feed('OPEN',12,step=.077)
    assert s.r.state=='READY' and s.c.status()['cadence_ok']


@pytest.mark.parametrize('change',[{'target_id':'someone-else'},{'authorized':False},{'owner_verified':False}])
def test_v_cannot_clear_someone_elses_review(change):
    from dataclasses import replace
    from airwrite.collection.core import Observation
    s=Sequence();s.finish();pending=s.r.pending
    for _ in range(15):
        s.now+=.1;s.frame+=1
        observation=Observation(s.frame,s.now,s.now,(640,480),'writer',(.4,.4),gesture='CANCEL')
        s.c.observe(s.r,replace(observation,**change))
    assert s.r.pending is pending and s.r.state=='REVIEW'


@pytest.mark.parametrize('pose,expected',[('OPEN','next'),('CANCEL','cancelled_review')])
def test_camera_pipeline_uses_supplied_pose_to_clear_review(tmp_path,monkeypatch,pose,expected):
    engine,classifier=web_engine(tmp_path);clock=[20.]
    selected=[pose_hand([True,False,False,False])]
    engine.detector.detect=lambda *args:selected
    monkeypatch.setattr('airwrite.collection.web.time',SimpleNamespace(monotonic=lambda:clock[0],time=time.time))
    buffer=io.BytesIO();Image.new('RGB',(640,480)).save(buffer,format='JPEG');image=base64.b64encode(buffer.getvalue()).decode()
    def frame(hand):
        selected[0]=hand;clock[0]+=.1
        return engine.frame({'client_id':'pose-camera','image':image,'captured_ms':time.time()*1000})
    for _ in range(10):frame(pose_hand([True,False,False,False]))
    for i in range(20):
        hand=pose_hand([True,False,False,False]);hand.points+=np.array([i*.004,i*.002]);frame(hand)
    for _ in range(10):result=frame(pose_hand([False]*4))
    assert result['state']=='REVIEW' and result['prediction'] and classifier.calls==2
    for _ in range(15):frame(pose_hand([False]*4))
    case=next(c for c in FIXTURES if c['expected']==pose)
    for _ in range(12):result=frame(from_case(case))
    assert result['state']=='READY' and result['prediction'] is None
    assert classifier.calls==2 # controls never rerun the letter classifier
    assert result['live_summary']['trials']==1 and len(list((tmp_path/'live').glob('*.json')))==1
    assert not (tmp_path/'untouched-training').exists()
