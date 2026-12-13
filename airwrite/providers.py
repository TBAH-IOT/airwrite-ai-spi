"""Provider API: process(frame_bgr, frame_id, captured_at) -> TargetContext | None.

Implement detection, stable person tracking, face authentication and pose in the
teammate module. Return geometry for THIS frame, and revoke on track ambiguity.
The engine deliberately does not implement face recognition or anti-spoofing.
"""
from .contracts import TargetContext


class DemoProvider:
    """Whole-frame collection/demo only. Hardware output is blocked by run.py."""

    def __init__(self, config):
        self.config = config

    def process(self, frame_bgr, frame_id, captured_at):
        return TargetContext(frame_id, "DEMO", True, captured_at + 0.4,
                             (0.0, 0.0, 1.0, 1.0), None)


class TeamProvider:
    def __init__(self, config):
        raise NotImplementedError(
            "Connect the teammate's same-frame auth/person/pose provider here. "
            "See docs/engine-4-spi.md and airwrite/contracts.py. There is no live auth bypass.")
