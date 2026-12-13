import json
from pathlib import Path

from airwrite.recognition import DrawingRecognizer
from test_recognition import FakeClassifier,drawing

ROOT=Path(__file__).resolve().parents[1]


def test_release_uses_only_personalized_primary_and_runs_one_inference():
    settings=json.loads((ROOT/'config/recognition.json').read_text(encoding='utf-8'))
    assert settings['primary_model']=='personalized_v5'
    assert [m['id'] for m in settings['models']]==['personalized_v5']
    assert 'k100_u200' not in json.dumps(settings)
    classifier=FakeClassifier()
    recognizer=DrawingRecognizer(settings['models'],classifier_factory=lambda spec:classifier)
    result=recognizer.recognize(drawing())
    assert set(result['models'])=={'personalized_v5'} and classifier.calls==1


def test_release_asset_manifest_has_only_main_classifier():
    manifest=json.loads((ROOT/'models/assets_manifest.json').read_text(encoding='utf-8'))
    checkpoints=[a['path'] for a in manifest['assets'] if a['path'].endswith('.pt')]
    assert checkpoints==['models/experiments/personalized_v5/classifier.pt']
