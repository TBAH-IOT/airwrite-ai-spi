from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from airwrite.collection.core import Observation
from airwrite.vision import Hand,HandDetector,gesture
from test_handsfree import Sequence,pose_hand


def test_index_starts_directly_without_open_hand_and_requires_stationary_dwell():
    s=Sequence()
    s.feed('DRAW',7,step=.077)
    assert s.r.state=='READY'
    s.feed('DRAW',4,step=.077)
    assert s.r.state=='DRAWING' and s.c.ink_active
    moving=Sequence()
    moving.feed('DRAW',20,point=lambda i:(.2+i*.02,.4),step=.077)
    assert moving.r.state=='READY'


def test_brief_other_pose_during_start_does_not_restart_dwell():
    s=Sequence();s.feed('DRAW',5,step=.077);s.feed('OTHER',1,step=.077)
    assert s.r.state=='READY' and not s.c.ink_active
    s.feed('DRAW',5,step=.077)
    assert s.r.state=='DRAWING'


@pytest.mark.parametrize('missing_frames',[1,2])
def test_short_hand_loss_preserves_one_stroke_without_invented_points(missing_frames):
    s=Sequence();s.start();s.feed('DRAW',8,point=(.42,.41),step=.077)
    count=sum(map(len,s.r.strokes))
    s.feed('MISSING',missing_frames,point=None,owner_verified=False,step=.077)
    assert s.r.state=='DRAWING' and sum(map(len,s.r.strokes))==count and not s.c.ink_active
    s.feed('DRAW',1,point=(.45,.42),step=.077)
    assert len(s.r.strokes)==1 and sum(map(len,s.r.strokes))==count+1
    assert s.r.tracking_bridges==1


def test_short_uncertain_pose_does_not_record_its_point_or_split_stroke():
    s=Sequence();s.start();s.feed('DRAW',8,point=(.42,.41),step=.077)
    count=sum(map(len,s.r.strokes))
    s.feed('OTHER',2,point=(1.,.8),step=.077)
    assert sum(map(len,s.r.strokes))==count and s.r.state=='DRAWING'
    s.feed('DRAW',1,point=(.45,.42),step=.077)
    assert len(s.r.strokes)==1 and sum(map(len,s.r.strokes))==count+1


@pytest.mark.parametrize('failure',['long_gap','large_motion','ambiguous_hands','stale','slow_frame'])
def test_gaps_outside_the_bridge_policy_are_never_connected(failure):
    s=Sequence();s.start();s.feed('DRAW',8,point=(.42,.41),step=.077)
    point=(.45,.42)
    if failure=='long_gap':s.feed('MISSING',3,point=None,owner_verified=False,step=.09)
    elif failure=='large_motion':
        s.feed('MISSING',1,point=None,owner_verified=False,step=.077);point=(.54,.41)
    elif failure=='ambiguous_hands':
        s.feed('MISSING',1,point=None,owner_verified=False,missing_reason='ambiguous_hands',step=.077)
    elif failure=='slow_frame':
        s.feed('DRAW',1,point=point,step=.3)
        assert len(s.r.strokes)==2 and s.r.tracking_bridges==0
        return
    else:
        s.now+=.077;s.frame+=1
        s.c.observe(s.r,Observation(s.frame,s.now-1,s.now,(640,480),'writer',(.43,.41),gesture='DRAW'))
    s.feed('DRAW',1,point=point,step=.077)
    assert len(s.r.strokes)==2 and s.r.tracking_bridges==0


def test_long_pose_uncertainty_lifts_pen_and_resumes_as_separate_stroke():
    s=Sequence();s.start();s.feed('DRAW',8,step=.077)
    s.feed('OTHER',4,step=.077)
    assert s.r.state=='PEN_UP'
    s.feed('DRAW',4,point=(.45,.42),step=.077)
    assert s.r.state=='DRAWING' and len(s.r.strokes)==2


@pytest.mark.parametrize('pose',['PEN_UP','OPEN','FINISH','CANCEL'])
def test_explicit_control_gestures_always_break_the_line_immediately(pose):
    s=Sequence();s.start();s.feed('DRAW',8,step=.077)
    count=sum(map(len,s.r.strokes));s.feed(pose,1,point=(1.,.8),step=.077)
    assert s.r.state=='PEN_UP' and sum(map(len,s.r.strokes))==count
    s.feed('DRAW',4,point=(.45,.42),step=.077)
    assert len(s.r.strokes)==2 and s.r.tracking_bridges==0


@pytest.mark.parametrize('change',[{'authorized':False},{'target_id':'other'},{'frame_size':(800,600)}])
def test_bridging_never_survives_owner_authorization_or_frame_size_change(change):
    s=Sequence();s.start();s.feed('DRAW',8,step=.077)
    s.now+=.077;s.frame+=1
    obs=Observation(s.frame,s.now,s.now,(640,480),'writer',(.43,.41),gesture='DRAW')
    s.c.observe(s.r,replace(obs,**change))
    assert s.r.state=='READY' and not s.r.strokes


@pytest.mark.parametrize('extended,pinch,expected',[
    ([True,False,False,False],False,'DRAW'),([True]*4,False,'OPEN'),
    ([False]*4,True,'FINISH'),([True,True,False,False],False,'CANCEL'),
    ([False,True,True,True],True,'PEN_UP')])
def test_world_landmarks_keep_gestures_under_large_camera_view_rotation(extended,pinch,expected):
    source=pose_hand(extended,pinch)
    world=np.column_stack((source.points,np.zeros(21)))
    a=np.deg2rad(78);b=np.deg2rad(65)
    ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]])
    world=world@ry.T@rx.T
    camera=Hand(world[:,:2].copy(),'Left',1.,world)
    assert gesture(camera,16/9)==expected


def test_index_with_partly_curled_other_fingers_is_still_a_drawing_pose():
    h=pose_hand([True,False,False,False])
    for mcp in (9,13,17):
        p=h.points[mcp+1]
        h.points[mcp+2]=p+[.06,-.085] # obtuse joint angle; old <135 rule failed
    assert gesture(h)=='DRAW'


def test_detector_exposes_world_landmarks_to_gesture_logic():
    h=pose_hand([True,False,False,False]);world=np.column_stack((h.points,np.zeros(21)))
    results=SimpleNamespace(hand_landmarks=[[SimpleNamespace(x=.5,y=.5) for _ in range(21)]],
        handedness=[[SimpleNamespace(category_name='Left',score=.99)]],
        hand_world_landmarks=[[SimpleNamespace(x=x,y=y,z=z) for x,y,z in world]])
    d=HandDetector.__new__(HandDetector);d.timestamp=-1
    d.mp=SimpleNamespace(Image=lambda **kwargs:kwargs,ImageFormat=SimpleNamespace(SRGB=1))
    d.detector=SimpleNamespace(detect_for_video=lambda *args:results)
    detected=d.detect(np.zeros((480,640,3),dtype='uint8'),(0,0,1,1),1.)
    assert len(detected)==1 and np.allclose(detected[0].world_points,world)
    assert gesture(detected[0],640/480)=='DRAW'
