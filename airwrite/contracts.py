from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetContext:
    frame_id: int
    track_id: str
    authorized: bool
    valid_until: float  # local time.monotonic(), never wall-clock/remote timestamps
    bbox: tuple[float, float, float, float]  # full-frame normalized x0,y0,x1,y1
    right_wrist: tuple[float, float] | None  # same frame, same coordinates
    ambiguous: bool = False

    def usable(self, frame_id: int, captured_at: float, now: float, config: dict,
               require_wrist: bool = True) -> bool:
        r = config["runtime"]
        nums = (*self.bbox, captured_at, now, self.valid_until)
        if not all(math.isfinite(v) for v in nums):
            return False
        x0, y0, x1, y1 = self.bbox
        geometry_ok = 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        wrist_ok = self.right_wrist is not None and all(
            math.isfinite(v) and 0 <= v <= 1 for v in self.right_wrist)
        return bool(
            self.authorized and not self.ambiguous and self.track_id
            and self.frame_id == frame_id and geometry_ok
            and 0 <= now - captured_at <= r["max_frame_age_ms"] / 1000
            and now < self.valid_until
            and self.valid_until <= captured_at + r["max_auth_lease_ms"] / 1000
            and (wrist_ok or not require_wrist)
        )
