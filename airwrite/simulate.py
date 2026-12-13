"""Deterministic protocol demonstration; labels are injected, not recognized."""
import argparse
import json
from pathlib import Path

from .protocol import DryTransport, load_config
from .safety import CommandGate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",default="config/reference.json")
    p.add_argument("--output",default="runs/protocol_demo.json")
    a = p.parse_args()
    config = load_config(a.config)
    bus = DryTransport()
    gate = CommandGate(config,bus)
    gate.update(0,True,"person-A")
    for i,label in enumerate(("S","G","R","T")):
        gate.update(i*0.2,True,"person-A")
        assert gate.submit(f"sample-{i}",label,True)
        assert not gate.submit(f"sample-{i}",label,True)
    assert not gate.submit("unknown","UNKNOWN",False)
    gate.update(1,False,None)
    assert not gate.submit("unauthorized","S",True)
    gate.close()
    report = {"kind":"synthetic protocol demo; not AI accuracy or electrical verification",
              "packets_hex":[p.hex().upper() for p in bus.sent],
              "duplicate_suppressed":True,"unknown_suppressed":True,"revoked_auth_suppressed":True}
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
