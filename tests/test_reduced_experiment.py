import json
from collections import Counter

import pytest

from airwrite.data import CLASSES
from airwrite.reduced_experiment import choose_reduced_rows
from airwrite.training import balanced_source_weights,sampling_report


def rows_fixture():
    rows=[]
    for label in CLASSES[:4]:
        rows.extend({'id':f'air-{label}-{i}','source':'air','label':label} for i in range(2))
        rows.extend({'id':f'public-{label}-{i}','source':'kaggle','label':label,'source_letter':label} for i in range(12))
    for letter in (chr(65+i) for i in range(26)):
        if letter in CLASSES[:4]:continue
        rows.extend({'id':f'unknown-{letter}-{i}','source':'kaggle','label':'UNKNOWN','source_letter':letter} for i in range(3))
    return rows


def test_exact_quotas_and_all_air_retained_without_mutating_source():
    rows=rows_fixture();before=json.dumps(rows,sort_keys=True)
    selected=choose_reduced_rows(rows,known_quota=5,unknown_quota=22)
    counts=Counter((r['source'],r['label']) for r in selected)
    for label in CLASSES[:4]:
        assert counts[('air',label)]==2
        assert counts[('kaggle',label)]==5
    assert counts[('kaggle','UNKNOWN')]==22
    assert len({r['source_letter'] for r in selected if r['label']=='UNKNOWN'})==22
    assert json.dumps(rows,sort_keys=True)==before


def test_subset_seed_is_reproducible_and_impossible_quota_fails():
    rows=rows_fixture()
    one=choose_reduced_rows(rows,5,22,42)
    two=choose_reduced_rows(rows,5,22,42)
    assert [r['id'] for r in one]==[r['id'] for r in two]
    with pytest.raises(ValueError):choose_reduced_rows(rows,100,22)


def test_reducing_counts_does_not_change_class_source_probability():
    rows=rows_fixture();small=choose_reduced_rows(rows,5,22)
    full_report=sampling_report(rows,balanced_source_weights(rows))
    small_report=sampling_report(small,balanced_source_weights(small))
    assert small_report['expected_source_probabilities']['air']==pytest.approx(.56)
    assert full_report['expected_source_probabilities']['air']==pytest.approx(.56)
    assert all(p==pytest.approx(.2) for p in small_report['expected_class_probabilities'].values())
