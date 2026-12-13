from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Observation:
    frame_id: int
    captured_at: float
    now: float
    frame_size: tuple[int, int]
    target_id: str
    point: tuple[float, float] | None
    authorized: bool = True
    owner_verified: bool = True
    gesture: str = "OTHER"
    missing_reason: str = "hand_missing"
    ink: bool = True


@dataclass(frozen=True)
class Drawing:
    sample_id: str
    target_id: str
    frame_size: tuple[int, int]
    duration: float
    strokes: tuple[tuple[tuple[float, float], ...], ...]
    raw_strokes: tuple[tuple[tuple[float, float, float], ...], ...]
    quality: dict
    quality_ok: bool
    quality_reasons: tuple[str, ...]
    dropped_jumps: int


class DrawingRecorder:
    """Deterministic core shared by collection and later recognition.

    Coordinates use full-frame height units: x=x_pixel/height, y=y_pixel/height.
    A short tracking gap pauses the pen; a long gap cancels the entire drawing.
    REVIEW freezes a completed drawing until accept/discard is called.
    """

    def __init__(self, config: dict, max_frame_age_ms=250,bridge_gap_ms=0,bridge_distance=.10):
        self.c = dict(config)
        for name, value in self.c.items():
            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid recorder setting: {name}")
        if not 0 < self.c["smooth_alpha"] <= 1:
            raise ValueError("smooth_alpha must be in (0,1]")
        if not isinstance(self.c["min_points"],int) or self.c["min_points"] < 2:
            raise ValueError("min_points must be an integer >=2")
        if self.c["min_duration_ms"] >= self.c["max_duration_ms"]:
            raise ValueError("Minimum drawing duration must be below maximum")
        if not math.isfinite(max_frame_age_ms) or max_frame_age_ms <= 0:
            raise ValueError("Invalid frame age limit")
        self.max_frame_age = max_frame_age_ms / 1000
        if (not math.isfinite(bridge_gap_ms) or not 0<=bridge_gap_ms<self.c['max_hand_gap_ms'] or
            not math.isfinite(bridge_distance) or not 0<bridge_distance<=self.c['max_jump']):
            raise ValueError('Invalid short-gap bridging policy')
        self.bridge_gap=bridge_gap_ms/1000
        self.bridge_distance=bridge_distance
        self.last_frame_id = -1
        self.last_now = -math.inf
        self.latest = None
        self.pending = None
        self.message = "Show your right hand, then press SPACE"
        self._clear()

    def _clear(self):
        self.state = "READY"
        self.strokes = []
        self.raw_strokes = []
        self.current = None
        self.raw_current = None
        self.started = None
        self.last_hand_at = None
        self.target = None
        self.frame_size = None
        self.dropped_jumps = 0
        self.gap_pending=False
        self.tracking_bridges=0
        self.pending = None

    def _break_line(self):
        self.current=self.raw_current=None
        self.gap_pending=False

    def _bridge_allowed(self,now,point=None):
        if not self.bridge_gap or self.raw_current is None:return False
        x,y,t=self.raw_current[-1]
        return (0<=now-(self.started+t)<=self.bridge_gap+1e-8 and
                (point is None or math.dist((x,y),point)<=self.bridge_distance))

    @staticmethod
    def _geometry_valid(obs):
        w, h = obs.frame_size
        if not (isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0):
            return False
        if obs.point is None:
            return False
        x, y = obs.point
        return math.isfinite(x) and math.isfinite(y) and 0 <= x <= w/h and 0 <= y <= 1

    def _usable(self, obs, now=None):
        now = obs.now if now is None else now
        return bool(obs.target_id and obs.authorized and obs.owner_verified
                    and math.isfinite(now) and math.isfinite(obs.captured_at)
                    and 0 <= now-obs.captured_at <= self.max_frame_age
                    and self._geometry_valid(obs))

    def observe(self, obs: Observation):
        if not math.isfinite(obs.now) or obs.now < self.last_now or obs.frame_id <= self.last_frame_id:
            self.cancel("Frame order or clock is invalid")
            self.latest = None
            return
        self.last_now, self.last_frame_id = obs.now, obs.frame_id
        self.latest = obs
        if self.state == "REVIEW":
            return
        if self.state == "READY":
            return
        if not obs.authorized or not obs.target_id or obs.target_id != self.target:
            self.cancel("Target changed or authorization was revoked")
            return
        if obs.frame_size != self.frame_size:
            self.cancel("Frame dimensions changed during writing")
            return
        if obs.now-self.started > self.c["max_duration_ms"]/1000:
            self.cancel("Drawing took too long; start again")
            return
        if not self._usable(obs):
            fresh=(math.isfinite(obs.captured_at) and 0<=obs.now-obs.captured_at<=self.max_frame_age)
            brief_missing=(fresh and obs.point is None and obs.missing_reason=='hand_missing' and
                           self.state=='DRAWING' and self._bridge_allowed(obs.now))
            if brief_missing:self.gap_pending=True
            else:self._break_line()
            if obs.now-self.last_hand_at >= self.c["max_hand_gap_ms"]/1000:
                self.cancel("Hand tracking lost; drawing discarded")
            else:
                self.message = "Tracking paused; no line is connected across the gap"
            return
        self.last_hand_at = obs.now
        if self.state == "DRAWING":
            if not obs.ink:
                if self._bridge_allowed(obs.now):self.gap_pending=True
                else:self._break_line()
            else:
                if self.bridge_gap and self.raw_current and not self._bridge_allowed(obs.now):
                    self._break_line()
                if self.gap_pending:
                    if self._bridge_allowed(obs.now,obs.point):self.tracking_bridges+=1
                    else:self._break_line()
                    self.gap_pending=False
                self._append(obs)

    def tick(self, now: float):
        """Call while the camera is stalled, even when there are no new frames."""
        if self.state not in ("DRAWING", "PEN_UP"):
            return
        if not math.isfinite(now) or now < self.last_now:
            self.cancel("Clock is invalid")
        elif now-self.last_hand_at >= self.c["max_hand_gap_ms"]/1000:
            self.cancel("No fresh hand frames; drawing discarded")
        elif now-self.started > self.c["max_duration_ms"]/1000:
            self.cancel("Drawing took too long; start again")
        elif self.latest is not None and now-self.latest.captured_at > self.max_frame_age:
            # Ordinary polls between consecutive camera frames must not lift the pen.
            self._break_line()

    def start(self, now=None) -> bool:
        if self.state != "READY" or self.latest is None or not self._usable(self.latest,now):
            self.message = "A fresh, unambiguous right hand is required to start"
            return False
        obs = self.latest
        self._clear()
        self.state = "DRAWING"
        self.started = self.last_hand_at = obs.now
        self.target, self.frame_size = obs.target_id, obs.frame_size
        self.message = "Recording: SPACE=pen up, ENTER=review"
        self._append(obs)
        return True

    def _append(self, obs):
        point = tuple(float(v) for v in obs.point)
        raw = (point[0], point[1], float(obs.now-self.started))
        if self.raw_current and math.dist(self.raw_current[-1][:2], point) > self.c["max_jump"]:
            self.dropped_jumps += 1
            self.current = self.raw_current = None
            self.message = "Large hand jump: pen lifted"
            return
        if self.current is None:
            self.current, self.raw_current = [point], [raw]
            self.strokes.append(self.current)
            self.raw_strokes.append(self.raw_current)
        else:
            a = self.c["smooth_alpha"]
            self.current.append(tuple(a*x+(1-a)*p for x,p in zip(point,self.current[-1])))
            self.raw_current.append(raw)

    def pen_up(self):
        if self.state == "DRAWING":
            self.state = "PEN_UP"
            self._break_line()
            self.message = "Pen lifted: move to the next stroke, SPACE=resume"

    def pen_down(self):
        if self.state == "PEN_UP":
            self.state = "DRAWING"
            self._break_line()
            self.message = "Recording resumed"

    def toggle_pen(self, now=None):
        if self.state == "READY":
            return self.start(now)
        if self.state == "DRAWING":
            self.pen_up()
        elif self.state == "PEN_UP":
            self.pen_down()
        return False

    def finish(self, now=None) -> Drawing | None:
        if self.state not in ("DRAWING", "PEN_UP") or self.latest is None:
            return None
        if not self._usable(self.latest,now):
            self.message = "Cannot finish: restore fresh hand tracking, or discard"
            return None
        points = [p for stroke in self.strokes for p in stroke]
        duration = self.latest.now-self.started
        extent = max((max(p[i] for p in points)-min(p[i] for p in points) for i in (0,1)), default=0)
        path = sum(math.dist(a,b) for stroke in self.strokes for a,b in zip(stroke,stroke[1:]))
        q = {"point_count":len(points),"stroke_count":len(self.strokes),"duration_ms":duration*1000,
             "extent":extent,"path_length":path}
        reasons = []
        if len(points) < self.c["min_points"]: reasons.append("too_few_points")
        if duration*1000 < self.c["min_duration_ms"]: reasons.append("too_short")
        if extent < self.c["min_extent"]: reasons.append("too_small")
        if path < self.c["min_path"]: reasons.append("too_little_motion")
        self.pending = Drawing(str(uuid.uuid4()),self.target,self.frame_size,duration,
            tuple(tuple(s) for s in self.strokes),tuple(tuple(s) for s in self.raw_strokes),
            q,not reasons,tuple(reasons),self.dropped_jumps)
        self.state = "REVIEW"
        self.message = "Review: Y=save, R=discard" if not reasons else "Quality rejected: R=discard and retry"
        return self.pending

    def accepted(self):
        if self.state != "REVIEW" or self.pending is None or not self.pending.quality_ok:
            raise ValueError("Only a reviewed drawing that passed quality checks can be accepted")
        result = self.pending
        self._clear()
        self.message = "Saved. Ready for the next drawing"
        return result

    def cancel(self, message="Drawing discarded"):
        self._clear()
        self.message = message
