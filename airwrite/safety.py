from __future__ import annotations

from .protocol import word


class CommandGate:
    """Legacy v0.1 gate, kept for historical tests. Runtime uses SpiEngine."""

    def __init__(self, config: dict, transport):
        self.config, self.transport = config, transport
        self.allowed = False
        self.track = None
        self.last_heartbeat = -1e30
        self.seen: set[str] = set()
        self.transport.send(word(config["control"]["stop"]))

    def update(self, now: float, allowed: bool, track: str | None):
        switched = self.track is not None and self.track != track
        if switched or (self.allowed and not allowed):
            self.transport.send(word(self.config["control"]["stop"]))
        self.allowed, self.track = allowed, track
        if allowed and now - self.last_heartbeat >= self.config["runtime"]["heartbeat_ms"] / 1000:
            self.transport.send(word(self.config["control"]["heartbeat"]))
            self.last_heartbeat = now

    def submit(self, sample_id: str, label: str | None, accepted: bool) -> bool:
        if sample_id in self.seen:
            return False
        self.seen.add(sample_id)
        # Bounded bookkeeping: stroke UUIDs never repeat within a run.
        if len(self.seen) > 4096:
            self.seen = {sample_id}
        if not self.allowed or not accepted or label not in self.config["commands"]:
            return False
        self.transport.send(word(self.config["commands"][label]["hex"]))
        return True

    def close(self):
        try:
            self.transport.send(word(self.config["control"]["stop"]))
        finally:
            self.transport.close()
