import copy
import json
from dataclasses import replace
from pathlib import Path

import pytest

from airwrite.collection.core import DrawingRecorder,Observation
from airwrite.collection.controls import GestureControls

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def collection_config():
    return json.loads((ROOT/"config/collection.json").read_text())


def observation(frame=1,t=0,point=(.3,.3),**changes):
    return Observation(frame,t,t,(640,480),"person-A",point,**changes)


def draw_candidate(config):
    recorder = DrawingRecorder(config["recorder"])
    recorder.observe(observation())
    assert recorder.start(0)
    for i in range(1,21):
        recorder.observe(observation(i+1,i*.03,(.3+i*.01,.3+i*.004)))
    return recorder,recorder.finish(.6)


def test_complete_drawing_requires_explicit_review(collection_config):
    r,sample = draw_candidate(collection_config)
    assert r.state == "REVIEW" and sample.quality_ok
    assert sample.quality["point_count"] == 21
    assert r.finish() is None
    r.observe(observation(99,1.0,(.8,.8)))
    assert r.pending is sample and len(sample.strokes[0]) == 21
    accepted = r.accepted()
    assert accepted is sample and r.state == "READY"
    with pytest.raises(ValueError): r.accepted()


def test_polling_between_frames_does_not_split_the_stroke(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    for i in range(1,20):
        r.tick((i-1)*.03+.01)
        r.observe(observation(i+1,i*.03,(.3+i*.005,.3)))
    assert len(r.strokes) == 1


def test_pen_up_preserves_separate_strokes(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(observation(2,.1,(.35,.3)))
    r.pen_up()
    r.observe(observation(3,.2,(.8,.8)))
    assert sum(map(len,r.strokes)) == 2
    r.pen_down()
    r.observe(observation(4,.3,(.8,.8)))
    r.observe(observation(5,.4,(.85,.8)))
    assert len(r.strokes) == 2 and r.raw_strokes[1][0][:2] == (.8,.8)


def test_short_tracking_loss_breaks_line_long_loss_cancels(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(observation(2,.1,None,owner_verified=False))
    r.observe(observation(3,.2,(.4,.4)))
    assert len(r.strokes) == 2
    r.observe(observation(4,.71,None,owner_verified=False))
    assert r.state == "READY" and not r.strokes


@pytest.mark.parametrize("change",[{"target_id":"person-B"},{"authorized":False},{"frame_size":(1280,720)}])
def test_identity_permission_and_size_changes_cancel(collection_config,change):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(replace(observation(2,.1),**change))
    assert r.state == "READY" and r.pending is None


def test_stale_start_and_camera_stall(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    assert not r.start(.3)
    r.observe(observation(2,.4))
    assert r.start(.4)
    r.tick(1.0)
    assert r.state == "READY"


def test_invalid_frame_order_discards_current_drawing(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(observation(1,.1))
    assert r.state == "READY" and r.latest is None


def test_large_jump_is_not_connected(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(observation(2,.1,(1,.8)))
    assert r.dropped_jumps == 1 and sum(map(len,r.strokes)) == 1
    r.observe(observation(3,.2,(1.01,.8)))
    assert len(r.strokes) == 2


def test_stationary_or_tiny_sample_cannot_be_accepted(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    for i in range(1,20): r.observe(observation(i+1,i*.03))
    sample = r.finish(.57)
    assert not sample.quality_ok and "too_small" in sample.quality_reasons
    with pytest.raises(ValueError): r.accepted()


def test_maximum_duration_cancels(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    r.observe(observation())
    r.start()
    r.observe(observation(2,11))
    assert r.state == "READY"


def test_gestures_use_pen_up_and_require_reset(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    driver = GestureControls(collection_config["gestures"])
    sequence = [(0,"OPEN"),(.4,"OPEN"),(.5,"DRAW"),(.9,"DRAW")]
    sequence += [(1+i*.03,"DRAW") for i in range(20)]
    sequence += [(1.7,"PEN_UP"),(1.8,"DRAW"),(1.9,"FINISH"),(2.51,"FINISH")]
    for i,(t,g) in enumerate(sequence):
        driver.observe(r,observation(i+1,t,(.3+.15*min(t,1.8),.3+.15*min(t,1.8)),gesture=g))
    assert r.state == "REVIEW" and len(r.pending.strokes) == 2
    r.accepted()
    driver.observe(r,observation(99,3,(.4,.4),gesture="DRAW"))
    driver.observe(r,observation(100,3.5,(.5,.5),gesture="DRAW"))
    assert r.state == "READY"


def test_gesture_identity_change_does_not_restart_on_same_frame(collection_config):
    r = DrawingRecorder(collection_config["recorder"])
    driver = GestureControls(collection_config["gestures"])
    for i,(t,g) in enumerate([(0,"OPEN"),(.4,"OPEN"),(.5,"DRAW"),(.9,"DRAW")]):
        driver.observe(r,observation(i+1,t,gesture=g))
    assert r.state == "DRAWING"
    driver.observe(r,replace(observation(10,1.0,gesture="DRAW"),target_id="B"))
    assert r.state == "READY"


@pytest.mark.parametrize("key,value",[("smooth_alpha",2),("min_points",1),("max_duration_ms",-1)])
def test_invalid_recorder_config_rejected(collection_config,key,value):
    c = copy.deepcopy(collection_config["recorder"])
    c[key] = value
    with pytest.raises(ValueError): DrawingRecorder(c)
