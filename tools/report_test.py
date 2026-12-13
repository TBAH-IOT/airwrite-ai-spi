import argparse
import json
from pathlib import Path

from airwrite.calibrate import operating_metrics,source_operating_metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions",default="runs/test_predictions.json")
    p.add_argument("--calibration",default="models/calibration.json")
    p.add_argument("--output",default="runs/test_report.json")
    a = p.parse_args()
    report = json.loads(Path(a.predictions).read_text(encoding="utf-8"))
    calibration = json.loads(Path(a.calibration).read_text(encoding="utf-8"))
    if report["split"] != "test":
        raise ValueError("This report requires the untouched test split")
    if report["checkpoint_sha256"] != calibration["checkpoint_sha256"]:
        raise ValueError("Model/calibration mismatch")
    result = {"threshold":calibration["threshold"],"margin":calibration["margin"],
              "classifier":report["metrics"],
              "classifier_by_source":report.get('metrics_by_source',{}),"scope":report.get('scope',[]),
              "command_gate":operating_metrics(report["samples"],calibration["threshold"],calibration["margin"]),
              "command_gate_by_source":source_operating_metrics(report['samples'],calibration['threshold'],calibration['margin']),
              "smoke_test":report.get("smoke_test",False)}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
