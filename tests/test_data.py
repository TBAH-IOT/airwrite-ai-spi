import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from airwrite.data import CLASSES, read_manifest
from airwrite.split import split_dataset
from airwrite.calibrate import operating_metrics


def write_samples(root, duplicate=False):
    rng = np.random.default_rng(1)
    for writer in range(3):
        for label in CLASSES:
            folder = root/label
            folder.mkdir(parents=True,exist_ok=True)
            name = f"{writer}-{label}"
            data = np.zeros((28,28),dtype=np.uint8) if duplicate else rng.integers(0,256,(28,28),dtype=np.uint8)
            Image.fromarray(data).save(folder/f"{name}.png")
            (folder/f"{name}.json").write_text(json.dumps({"id":name,"label":label,
                 "writer":str(writer),"session":"day1","source":"air"}))


def test_writer_split_has_no_group_or_hash_leakage(tmp_path):
    raw,out = tmp_path/"raw",tmp_path/"split"
    write_samples(raw)
    split_dataset(raw,out)
    rows = [read_manifest(out/f"{s}.jsonl") for s in ("train","val","test")]
    for i in range(3):
        for j in range(i+1,3):
            assert not {r["writer"] for r in rows[i]} & {r["writer"] for r in rows[j]}
            assert not {r["sha256"] for r in rows[i]} & {r["sha256"] for r in rows[j]}


def test_duplicate_image_cannot_cross_split(tmp_path):
    raw = tmp_path/"raw"
    write_samples(raw,duplicate=True)
    with pytest.raises(ValueError,match="Identical image"): split_dataset(raw,tmp_path/"split")


def test_public_source_is_added_to_train_only(tmp_path):
    raw,public,out=tmp_path/'raw',tmp_path/'public',tmp_path/'split'
    write_samples(raw)
    rng=np.random.default_rng(75)
    for label in CLASSES:
        folder=public/label
        folder.mkdir(parents=True,exist_ok=True)
        Image.fromarray(rng.integers(0,256,(28,28),dtype=np.uint8)).save(folder/'public.png')
        (folder/'public.json').write_text(json.dumps({'id':f'public-{label}','label':label,
            'writer':'public-unknown-writer','session':'v5','source':'kaggle'}))
    split_dataset(raw,out,public=public)
    train=read_manifest(out/'train.jsonl')
    assert sum(r['source']=='kaggle' for r in train)==5
    for role in ('val','test'):
        assert all(r['source']=='air' for r in read_manifest(out/f'{role}.jsonl'))


def test_unknown_false_acceptance_is_measured():
    rows = [{"label":"UNKNOWN","probabilities":[.9,.025,.025,.025,.025]},
            {"label":"S","probabilities":[.95,.01,.01,.01,.02]},
            {"label":"G","probabilities":[.95,.01,.01,.01,.02]}]
    m = operating_metrics(rows,.8,.1)
    assert m["unknown_false_accept_rate"] == 1
    assert m["correct_accept"] == 1 and m["wrong_accept"] == 1
