from __future__ import annotations

import math
import uuid
from dataclasses import dataclass


@dataclass
class Sample:
    sample_id: str
    strokes: list[list[tuple[float, float]]]
    duration: float


class StrokeRecorder:
    """IDLE -> ACTIVE -> WAIT_RESET; DRAW/PEN_UP preserve separate strokes."""

    def __init__(self, config: dict):
        self.c = config
        self.reset()

    def reset(self):
        self.state = "IDLE"
        self.strokes = []
        self.current = None
        self.hold_gesture = None
        self.hold_since = 0.0
        self.started = 0.0
        self.last_seen = None

    def cancel(self):
        self.reset()
        self.state = "WAIT_RESET"

    def update(self, now: float, gesture: str, point=None) -> Sample | None:
        if gesture != self.hold_gesture:
            self.hold_gesture, self.hold_since = gesture, now
        held = (now - self.hold_since) * 1000
        if gesture != "MISSING":
            self.last_seen = now
        if self.state == "WAIT_RESET":
            if gesture == "OPEN" and held >= self.c["reset_hold_ms"]:
                self.reset()
            return None
        if self.state == "IDLE":
            if gesture == "DRAW" and point is not None and held >= self.c["start_hold_ms"]:
                self.state, self.started = "ACTIVE", now
            else:
                return None
        if (now - self.started) * 1000 > self.c["max_duration_ms"]:
            self.cancel()
            return None
        if gesture == "FINISH" and held >= self.c["finish_hold_ms"]:
            sample = Sample(str(uuid.uuid4()), self.strokes, now - self.started)
            self.cancel()
            return sample
        if gesture != "DRAW" or point is None:
            self.current = None
            return None
        if not all(math.isfinite(v) for v in point):
            self.current = None
            return None
        if self.current is None:
            self.current = [tuple(point)]
            self.strokes.append(self.current)
        else:
            previous = self.current[-1]
            if math.dist(previous, point) > self.c["max_jump"]:
                self.current = [tuple(point)]
                self.strokes.append(self.current)
            else:
                a = self.c["smooth_alpha"]
                self.current.append(tuple(a * x + (1-a) * p for x, p in zip(point, previous)))
        return None


def quality(sample: Sample, config: dict) -> tuple[bool, str]:
    points = [p for s in sample.strokes for p in s]
    if sample.duration * 1000 < config["min_duration_ms"]:
        return False, "too_short"
    if len(points) < config["min_points"]:
        return False, "too_few_points"
    extent = max(max(p[i] for p in points) - min(p[i] for p in points) for i in (0, 1))
    if extent < config["min_extent"]:
        return False, "too_small"
    path = sum(math.dist(a, b) for s in sample.strokes for a, b in zip(s, s[1:]))
    if path < 2 * config["min_extent"]:
        return False, "too_little_motion"
    return True, "ok"
