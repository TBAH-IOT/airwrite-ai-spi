import json
from dataclasses import replace

import numpy as np
import pytest

from airwrite.collection.storage import DatasetStore,identifier
from airwrite.collection.audit import audit_dataset
from airwrite.collection.cli import handle_key,pick_single_right
from airwrite.collection.controls import GestureControls
from airwrite.vision import Hand
from test_collection_core import collection_config,draw_candidate


def test_save_audit_hash_metadata_and_no_overwrite(collection_config,tmp_path):
    r,drawing = draw_candidate(collection_config)
    store = DatasetStore(tmp_path/"raw")
    path = store.save(drawing,"S","writer01","day01",{"synthetic":True})
    row = json.loads(path.read_text())
    assert row["label"] == "S" and row["writer"] == "writer01"
    assert len(row["raw_strokes_x_y_t"][0]) == 21
    report = audit_dataset(tmp_path/"raw")
    assert report["valid_samples"] == 1 and report["synthetic_samples"] == 1 and not report["issues"]
    original = path.read_bytes()
    with pytest.raises(FileExistsError): store.save(drawing,"S","writer01","day01",{})
    assert path.read_bytes() == original
    assert store.counts("writer01","day01")["S"] == 1


def test_same_drawing_cannot_be_relabelled_and_saved_twice(collection_config,tmp_path):
    _,drawing=draw_candidate(collection_config)
    store=DatasetStore(tmp_path/'raw')
    store.save(drawing,'S','w1','d1',{})
    with pytest.raises(FileExistsError): store.save(drawing,'G','w1','d1',{})
    assert store.counts()['G']==0


def test_interrupted_second_commit_rolls_back_png(collection_config,tmp_path,monkeypatch):
    import airwrite.collection.storage as storage
    _,drawing = draw_candidate(collection_config)
    original_replace = storage.os.replace
    def fail_json(source,destination):
        if destination.suffix == ".json": raise OSError("injected write failure")
        original_replace(source,destination)
    monkeypatch.setattr(storage.os,"replace",fail_json)
    store = DatasetStore(tmp_path/"raw")
    with pytest.raises(OSError): store.save(drawing,"S","w1","d1",{})
    assert not list((tmp_path/"raw").rglob("*.png"))
    assert not list((tmp_path/"raw").rglob("*.json"))
    assert not list((tmp_path/"raw").rglob("*.lock"))


def test_audit_finds_corruption_and_orphan(collection_config,tmp_path):
    _,drawing = draw_candidate(collection_config)
    store = DatasetStore(tmp_path/"raw")
    path = store.save(drawing,"S","w1","d1",{})
    path.with_suffix(".png").write_bytes(b"not a PNG")
    (path.parent/"orphan.png").write_bytes(b"partial")
    report = audit_dataset(tmp_path/"raw")
    assert report["valid_samples"] == 0 and len(report["issues"]) == 2


def test_keyboard_review_prevents_duplicate_save_and_label_change(collection_config,tmp_path):
    r,drawing = draw_candidate(collection_config)
    store = DatasetStore(tmp_path/"raw")
    controls = GestureControls(collection_config["gestures"])
    args = (store,"S","w1","d1",{},controls,"manual",.6)
    label,_ = handle_key(ord("2"),r,*args)
    assert label == "S" and r.state == "REVIEW"
    handle_key(ord("y"),r,*args)
    handle_key(ord("y"),r,*args)
    assert store.counts()["S"] == 1 and r.state == "READY"


def test_write_failure_preserves_review(collection_config,tmp_path,monkeypatch):
    r,drawing = draw_candidate(collection_config)
    store = DatasetStore(tmp_path/"raw")
    def fail(*args,**kwargs): raise OSError("disk full")
    monkeypatch.setattr(store,"save",fail)
    handle_key(ord("y"),r,store,"S","w1","d1",{},GestureControls(collection_config["gestures"]),"manual",.6)
    assert r.state == "REVIEW" and r.pending is drawing


@pytest.mark.parametrize("value",["../escape","with space","", "x"*65,"bad/name"])
def test_identifiers_cannot_escape_dataset(value):
    with pytest.raises(ValueError): identifier(value)


def test_multiple_right_hands_are_ambiguous():
    a = Hand(np.zeros((21,2)),"Right",.99)
    b = Hand(np.zeros((21,2)),"Right",.8)
    left = Hand(np.zeros((21,2)),"Left",.99)
    assert pick_single_right([a,b],False,.75)[0] is None
    assert pick_single_right([a,left],False,.75)[0] is a
    assert pick_single_right([a,left],True,.75)[0] is left
