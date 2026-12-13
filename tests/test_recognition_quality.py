import json
import time
from pathlib import Path

import pytest

from airwrite.collection.core import Observation
from airwrite.recognition_web import RecognitionWeb
from test_recognition import make_recognizer,EmptyDetector

ROOT=Path(__file__).resolve().parents[1]


def engine_at(tmp_path,min_points=8):
    config=json.loads((ROOT/'config/collection.json').read_text(encoding='utf-8'))
    recognizer,classifier=make_recognizer()
    engine=RecognitionWeb(config,recognizer,tmp_path/'eval',detector=EmptyDetector(),
        training_directory=tmp_path/'raw',min_points=min_points)
    assert config['recorder']['min_points']==12
    return engine,classifier


def test_complete_eleven_point_s_can_reach_classifier_without_changing_collector(tmp_path):
    engine,classifier=engine_at(tmp_path)
    points=[(.40,.15),(.34,.16),(.30,.20),(.31,.25),(.35,.29),(.39,.33),
            (.40,.38),(.38,.42),(.34,.44),(.30,.44),(.29,.43)]
    start=time.monotonic()-.8
    r=engine.recorder
    for index,point in enumerate(points):
        now=start+index*.07
        r.observe(Observation(index+1,now,now,(640,480),'writer1',point))
        if index==0:assert r.start(now)
    sample=r.finish()
    assert sample is not None and sample.quality_ok and sample.quality['point_count']==11
    engine._complete()
    assert classifier.calls==2 and engine.prediction['models']['full']['accepted']
    engine.close()


def test_less_than_eight_points_stays_rejected(tmp_path):
    engine,classifier=engine_at(tmp_path)
    start=time.monotonic()-.6;r=engine.recorder
    for i in range(7):
        now=start+i*.07;r.observe(Observation(i+1,now,now,(640,480),'writer1',(.2+i*.025,.2+i*.01)))
        if i==0:r.start(now)
    sample=r.finish()
    assert not sample.quality_ok and 'too_few_points' in sample.quality_reasons
    engine._complete()
    assert classifier.calls==0 and not engine.prediction['models']['full']['accepted']
    engine.close()


def test_recognition_point_floor_cannot_be_lowered_to_a_few_points(tmp_path):
    with pytest.raises(ValueError,match='at least 8'):engine_at(tmp_path,7)
