import copy
import math
from pathlib import Path

import numpy as np
import pytest

from airwrite.contracts import TargetContext
from airwrite.protocol import DryTransport, encode, load_config, word
from airwrite.safety import CommandGate
from airwrite.stroke import Sample, StrokeRecorder, quality
from airwrite.images import render
from airwrite.vision import Hand, choose_owner

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT/"config/reference.json")


def test_binary_not_ascii():
    assert encode(word("E034")) == b"\xe0\x34"
    assert encode(word("0224")) == b"\x02\x24"


@pytest.mark.parametrize("text",["E03","E0340","0xE034","ZZZZ",1234])
def test_invalid_hex(text):
    with pytest.raises(ValueError): word(text)


def test_code_collision_blocked(config,tmp_path):
    import json
    config["control"]["stop"] = config["commands"]["S"]["hex"]
    path = tmp_path/"bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError,match="distinct"): load_config(path)


def test_gate_duplicate_revoke_and_heartbeat(config):
    bus = DryTransport()
    gate = CommandGate(config,bus)
    assert bus.sent == [b"\x00\x00"]
    assert not gate.submit("before-auth","S",True)
    gate.update(0,True,"A")
    assert bus.sent[-1] == bytes.fromhex("A55A")
    size = len(bus.sent)
    gate.update(.05,True,"A")
    assert len(bus.sent) == size
    assert gate.submit("one","S",True)
    assert not gate.submit("one","S",True)
    assert not gate.submit("unknown","UNKNOWN",True)
    gate.update(.2,False,None)
    assert bus.sent[-1] == bytes.fromhex("0000")
    assert not gate.submit("after-auth","S",True)
    gate.update(.3,True,"A")
    assert not gate.submit("after-auth","S",True)


def test_person_switch_stops(config):
    bus = DryTransport()
    gate = CommandGate(config,bus)
    gate.update(0,True,"A")
    gate.submit("one","S",True)
    gate.update(.01,True,"B")
    assert bus.sent[-1] == bytes.fromhex("0000")


def test_auth_contract_rejects_stale_wrong_frame_and_missing_wrist(config):
    good = TargetContext(3,"A",True,10.4,(.1,.1,.9,.9),(.4,.5))
    assert good.usable(3,10,10.1,config)
    assert not good.usable(4,10,10.1,config)
    assert not good.usable(3,10,10.3,config)
    for change in ({"authorized":False},{"ambiguous":True},{"right_wrist":None},
                   {"valid_until":11},{"bbox":(0,0,math.nan,1)}):
        from dataclasses import replace
        assert not replace(good,**change).usable(3,10,10.1,config)


def test_multistroke_finish_once_and_reset(config):
    r = StrokeRecorder(config["stroke"])
    r.update(0,"DRAW",(.1,.1))
    r.update(.36,"DRAW",(.1,.1))
    for i in range(15): r.update(.4+i*.02,"DRAW",(.1+i*.005,.1+i*.005))
    r.update(.8,"PEN_UP")
    r.update(.9,"DRAW",(.2,.1))
    r.update(1.0,"DRAW",(.2,.2))
    r.update(1.1,"FINISH")
    sample = r.update(1.71,"FINISH")
    assert sample is not None and len(sample.strokes) == 2
    assert quality(sample,config["stroke"])[0]
    assert r.update(2,"FINISH") is None
    r.update(2.1,"OPEN")
    r.update(2.5,"OPEN")
    assert r.state == "IDLE"


def test_jump_does_not_connect_and_cancel_requires_reset(config):
    r = StrokeRecorder(config["stroke"])
    r.update(0,"DRAW",(.1,.1))
    r.update(.36,"DRAW",(.1,.1))
    r.update(.4,"DRAW",(.9,.9))
    assert len(r.strokes) == 2
    r.cancel()
    r.update(3,"DRAW",(.2,.2))
    assert r.state == "WAIT_RESET"


def test_quality_rejects_empty_and_stationary(config):
    assert not quality(Sample("empty",[],1),config["stroke"])[0]
    assert not quality(Sample("dot",[[(.2,.2)]*20],1),config["stroke"])[0]


def test_renderer_preserves_pen_up():
    image = np.asarray(render([[(-1,-1),(-1,1)],[(1,-1),(1,1)]]))
    assert image.shape == (224,224)
    assert image[:,112].max() == 0
    assert image.max() == 255


def make_hand(wrist):
    points = np.zeros((21,2))
    points[0] = wrist
    return Hand(points,"Right",.99)


def test_right_hand_ownership_and_ambiguity(config):
    target = TargetContext(1,"A",True,1,(0,0,1,1),(.4,.4))
    right,other = make_hand((.41,.41)),make_hand((.8,.8))
    assert choose_owner([other,right],target,config) is right
    assert choose_owner([right,make_hand((.42,.42))],target,config) is None
    assert choose_owner([right,other],target,config,demo=True) is None
    assert choose_owner([make_hand((.9,.9))],target,config) is None
