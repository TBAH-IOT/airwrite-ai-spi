import json
from pathlib import Path

import pytest

from airwrite.model import model_hash


def test_live_deployment_rejects_smoke_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    from airwrite.model import build_model, Classifier
    from airwrite.images import RENDER_VERSION
    checkpoint = tmp_path/"model.pt"
    torch.save({"state_dict":build_model().state_dict(),"classes":["S","G","R","T","UNKNOWN"],
                "render_version":RENDER_VERSION,"smoke_test":True},checkpoint)
    calibration = tmp_path/"calibration.json"
    calibration.write_text(json.dumps({"checkpoint_sha256":model_hash(checkpoint),"threshold":.8,
                                      "margin":.2,"deployment_confirmed":True}))
    with pytest.raises(ValueError,match="smoke-test"):
        Classifier(checkpoint,calibration,require_confirmed=True)


def test_live_engine_rejects_demo_before_opening_spi(monkeypatch):
    import sys
    from airwrite.run import main
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(sys,"argv",["run","--config",str(root/"config/reference.json"),"--spi"])
    with pytest.raises(SystemExit) as e:
        main()
    assert e.value.code == 2
