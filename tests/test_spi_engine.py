import copy
import json
import sqlite3
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from airwrite.protocol import DryTransport, SpiTransport, encode, load_config, validate_config
from airwrite.spi_engine import SpiEngine

ROOT = Path(__file__).resolve().parents[1]


class Clock:
    def __init__(self): self.now = 10.
    def __call__(self): return self.now


def prediction(sample='sample1', label='S', accepted=True):
    return {'sample_id': sample, 'quality_ok': True, 'models': {
        'main': {'label': label, 'accepted': accepted,
                 'decision_label': label if accepted else 'UNKNOWN',
                 'command_candidate': label if accepted else None,
                 'checkpoint_sha256': 'fixture-only'},
        'comparison': {'label': 'T', 'accepted': True, 'decision_label': 'T', 'command_candidate': 'T'}}}


@pytest.fixture
def setup_engine(tmp_path):
    config = load_config(ROOT/'config/reference.json')
    clock = Clock()
    bus = DryTransport(verbose=False)
    engine = SpiEngine(config, bus, tmp_path/'spi.sqlite3', 'main', clock=clock, background=False)
    yield engine, bus, clock, config
    engine.close()


def observe(engine, clock, target='A', **kwargs):
    return engine.observe(target, clock(), clock()+.4, authorized=True, owner_verified=True, **kwargs)


@pytest.mark.parametrize('label,expected', [('S','E034'),('G','FA59'),('R','14DB'),('T','2A33')])
def test_only_primary_model_maps_to_exact_two_binary_bytes(setup_engine, label, expected):
    e,b,c,_ = setup_engine
    ticket = observe(e,c)
    result = e.submit_prediction(prediction(label=label), 'A', ticket)
    assert result['outcome'] == 'simulated'
    assert b.sent == [bytes.fromhex('0000'), bytes.fromhex(expected)]
    assert all(type(packet) is bytes and len(packet)==2 for packet in b.sent)
    assert e.status()['last_command']['hex_bytes'] == bytes.fromhex(expected).hex(' ').upper()


@pytest.mark.parametrize('change,reason', [
    ('unknown','model_rejected'),('threshold','model_rejected'),('quality','quality_rejected'),
    ('missing','primary_model_missing'),('candidate','model_rejected'),('decision','model_rejected')])
def test_rejection_never_uses_accepted_comparison_model(setup_engine, change, reason):
    e,b,c,_ = setup_engine
    ticket = observe(e,c)
    p = prediction()
    if change=='unknown': p['models']['main'].update(label='UNKNOWN',decision_label='UNKNOWN',command_candidate=None)
    if change=='threshold': p['models']['main']['accepted']=False
    if change=='quality': p['quality_ok']=False
    if change=='missing': del p['models']['main']
    if change=='candidate': p['models']['main']['command_candidate']='G'
    if change=='decision': p['models']['main']['decision_label']='UNKNOWN'
    assert e.submit_prediction(p,'A',ticket)['reason']==reason
    assert b.sent == [b'\0\0']


def test_duplicate_survives_restart_and_new_sample_same_letter_is_allowed(setup_engine, tmp_path):
    e,b,c,config = setup_engine
    ticket = observe(e,c)
    assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='simulated'
    assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='duplicate'
    assert e.submit_prediction(prediction('second'),'A',ticket)['outcome']=='simulated'
    e.close()
    bus = DryTransport(verbose=False)
    other = SpiEngine(config,bus,tmp_path/'spi.sqlite3','main',clock=c,background=False)
    try:
        ticket = observe(other,c)
        assert other.submit_prediction(prediction(),'A',ticket)['outcome']=='duplicate'
        assert bus.sent == [b'\0\0']
    finally: other.close()


def test_no_forgetting_after_old_4096_limit(setup_engine):
    original,_,c,config=setup_engine
    e=SpiEngine(config,DryTransport(verbose=False,history_limit=8),':memory:','main',clock=c,background=False)
    try:
        ticket=observe(e,c)
        for i in range(4100): assert e.submit_prediction(prediction(str(i)),'A',ticket)['outcome']=='simulated'
        assert e.submit_prediction(prediction('0'),'A',ticket)['outcome']=='duplicate'
        assert e.status()['counts']['command']==4100
    finally:e.close()


def test_rejected_sample_is_not_replayed_when_auth_arrives(setup_engine):
    e,b,c,_=setup_engine
    assert e.submit_prediction(prediction(),'A',None)['outcome']=='rejected'
    ticket=observe(e,c)
    assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='duplicate'
    assert b.sent==[b'\0\0']


def test_unknown_stops_previous_motion_but_has_no_own_code(setup_engine):
    e,b,c,_=setup_engine
    ticket=observe(e,c)
    e.submit_prediction(prediction(),'A',ticket)
    e.submit_prediction(prediction('unknown','UNKNOWN',False),'A',ticket)
    assert b.sent==[b'\0\0',bytes.fromhex('E034'),b'\0\0']
    assert not e.status()['active_command']


def test_heartbeat_expires_with_camera_even_without_status_poll(setup_engine):
    e,b,c,_=setup_engine
    observe(e,c);e.tick()
    assert b.sent[-1]==bytes.fromhex('A55A')
    c.now+=.05;e.tick()
    assert e.status()['counts']['heartbeat']==1
    c.now+=.06;e.tick()
    assert e.status()['counts']['heartbeat']==2
    c.now+=.15;e.tick()
    assert b.sent[-1]==b'\0\0'
    size=len(b.sent)
    for _ in range(10):c.now+=.1;e.tick()
    assert len(b.sent)==size
    assert not e.status()['context_valid']


def test_worker_sends_stop_independently_of_camera_and_ui(tmp_path):
    config=load_config(ROOT/'config/reference.json')
    config['runtime'].update(max_frame_age_ms=80,heartbeat_ms=20,max_auth_lease_ms=100)
    stopped=threading.Event()
    class Bus(DryTransport):
        def send(self,code):
            super().send(code)
            if code==0 and len(self.sent)>1:stopped.set()
    bus=Bus(verbose=False)
    e=SpiEngine(config,bus,tmp_path/'thread.sqlite3','main')
    try:
        now=time.monotonic()
        e.observe('A',now,now+.1,authorized=True,owner_verified=True)
        assert stopped.wait(1), 'Worker must STOP without any further frame/status request'
        count=e.status()['counts']['heartbeat']
        assert count>=1
        assert not e.status()['context_valid']
        assert e.status()['events'][-1]['reason']=='context_expired'
    finally:e.close()


def test_person_switch_and_regrant_same_person_invalidates_old_inference_ticket(setup_engine):
    e,b,c,_=setup_engine
    old=observe(e,c,'A')
    observe(e,c,'B');ticket=observe(e,c,'A')
    assert old!=ticket and b.sent[-1]==b'\0\0'
    assert e.submit_prediction(prediction(),'A',old)['reason']=='context_changed'
    assert e.submit_prediction(prediction('new'),'A',ticket)['outcome']=='simulated'


def test_slow_inference_cannot_dispatch_after_frame_lease(setup_engine):
    e,b,c,_=setup_engine
    ticket=observe(e,c)
    c.now+=.3
    assert e.submit_prediction(prediction(),'A',ticket)['reason']=='context_unavailable'
    assert b.sent==[b'\0\0',b'\0\0']


@pytest.mark.parametrize('invalid', ['auth','owner','future','stale','lease','out_of_order','nan'])
def test_invalid_context_revokes_and_stops(setup_engine,invalid):
    e,b,c,_=setup_engine
    observe(e,c)
    args=dict(target_id='A',captured_at=c(),valid_until=c()+.4,authorized=True,owner_verified=True)
    if invalid=='auth':args['authorized']=False
    if invalid=='owner':args['owner_verified']=False
    if invalid=='future':args['captured_at']+=1
    if invalid=='stale':args['captured_at']-=1
    if invalid=='lease':args['valid_until']+=1
    if invalid=='out_of_order':args['captured_at']-=.01
    if invalid=='nan':args['captured_at']=float('nan')
    assert e.observe(**args) is None
    assert b.sent[-1]==b'\0\0' and not e.status()['context_valid']


def test_uncertain_transport_failure_latches_and_never_retries(tmp_path):
    config=load_config(ROOT/'config/reference.json');clock=Clock()
    class Broken(DryTransport):
        def send(self,code):
            super().send(code)
            if code==0xE034:raise OSError('uncertain TX')
    bus=Broken(verbose=False)
    e=SpiEngine(config,bus,tmp_path/'failure.sqlite3','main',clock=clock,background=False)
    try:
        ticket=observe(e,clock)
        assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='transport_error'
        assert bus.sent==[b'\0\0',bytes.fromhex('E034'),b'\0\0']
        assert e.status()['fault'] and observe(e,clock) is None
        e.tick()
        assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='duplicate'
        assert e.submit_prediction(prediction('other'),'A',ticket)['reason']=='fault_latched'
        assert len(bus.sent)==3
    finally:e.close()


def test_journal_failure_blocks_command(setup_engine,monkeypatch):
    e,b,c,_=setup_engine
    ticket=observe(e,c)
    def fail(_):raise sqlite3.OperationalError('disk full')
    monkeypatch.setattr(e.journal,'claim',fail)
    assert e.submit_prediction(prediction(),'A',ticket)['outcome']=='journal_error'
    assert b.sent==[b'\0\0',b'\0\0']
    assert e.status()['fault']


def test_slow_durable_commit_cannot_send_after_lease(setup_engine,monkeypatch):
    e,b,c,_=setup_engine
    ticket=observe(e,c)
    claim=e.journal.claim
    def slow(row):
        result=claim(row)
        c.now+=.3
        return result
    monkeypatch.setattr(e.journal,'claim',slow)
    assert e.submit_prediction(prediction(),'A',ticket)['reason']=='context_unavailable'
    assert b.sent==[b'\0\0',b'\0\0']


def test_explicit_stop_shutdown_and_close_are_idempotent(setup_engine):
    e,b,c,_=setup_engine
    ticket=observe(e,c)
    e.submit_prediction(prediction(),'A',ticket)
    e.stop('gesture_cancel')
    assert b.sent[-1]==b'\0\0' and not e.status()['context_valid']
    e.close();size=len(b.sent);e.close();e.tick()
    assert len(b.sent)==size and e.status()['closed']
    assert e.submit_prediction(prediction('after-close'),'A',ticket)['outcome']=='closed'


def confirmed_config():
    config=load_config(ROOT/'config/reference.json')
    config.update(mapping_confirmed=True,control_codes_confirmed=True)
    config['spi']['hardware_confirmed']=True
    return config


def test_real_spi_is_locked_before_import_or_open():
    with pytest.raises(ValueError,match='confirmed'):SpiTransport(load_config(ROOT/'config/reference.json'))


def test_real_transport_uses_one_xfer2_for_two_bytes_and_hardware_cs(monkeypatch):
    class Device:
        def __init__(self):self.calls=[];self.closed=False
        def open(self,*args):self.opened=args
        def xfer2(self,packet):self.calls.append(packet)
        def close(self):self.closed=True
    device=Device()
    monkeypatch.setitem(sys.modules,'spidev',types.SimpleNamespace(SpiDev=lambda:device))
    bus=SpiTransport(confirmed_config())
    bus.send(0x0224);bus.close()
    assert device.calls==[[0x02,0x24]] and device.closed
    assert device.bits_per_word==8 and device.lsbfirst is False and device.mode==0
    assert device.no_cs is False and device.cshigh is False


def test_physical_mode_refuses_local_demo_context(tmp_path):
    class PhysicalStub(DryTransport):physical=True
    c=Clock();bus=PhysicalStub(verbose=False)
    e=SpiEngine(confirmed_config(),bus,tmp_path/'physical-stub.sqlite3','main',mode='spi',clock=c,background=False)
    try:
        assert observe(e,c) is None
        assert observe(e,c,source='team_provider') is not None
    finally:e.close()


@pytest.mark.parametrize('field,value',[('heartbeat_ms',0),('heartbeat_ms',float('nan')),
    ('heartbeat_ms',200),('max_auth_lease_ms',float('inf')),('max_frame_age_ms',-1),('receiver_timeout_ms',200)])
def test_bad_timings_block_startup(field,value):
    config=load_config(ROOT/'config/reference.json')
    config['runtime'][field]=value
    with pytest.raises(ValueError):validate_config(config)


@pytest.mark.parametrize('value',[True,1.5,-1,65536])
def test_binary_encoder_rejects_non_uint16(value):
    with pytest.raises(ValueError):encode(value)
