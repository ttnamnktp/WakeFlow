"""Directional cycle detector. No MediaPipe, wavelets, or trained phase model."""
from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class DirectionalOptions:
    start_speed: float = 0.025
    stop_speed: float = 0.012
    direction_hold_s: float = 0.12
    initial_still_s: float = 0.30
    finish_still_s: float = 0.20
    min_excursion: float = 0.035
    min_cycle_s: float = 0.8
    max_cycle_s: float = 8.0
    min_return_ratio: float = 0.65
    max_return_ratio: float = 1.60
    max_gap_s: float = 0.45
    missing_tolerance_s: float = 0.35
    cooldown_s: float = 0.30
    smoothing_tau_s: float = 0.08

    def __post_init__(self):
        if not all(isfinite(v) and v >= 0 for v in vars(self).values()):
            raise ValueError("Options must be finite and nonnegative")
        if not 0 < self.stop_speed < self.start_speed:
            raise ValueError("Require 0 < stop_speed < start_speed")
        if not 0 < self.min_cycle_s < self.max_cycle_s:
            raise ValueError("Invalid cycle duration limits")
        if not 0 < self.min_return_ratio <= self.max_return_ratio:
            raise ValueError("Invalid return ratio limits")
        if self.max_gap_s == 0 or self.min_excursion == 0:
            raise ValueError("Gap and excursion limits must be positive")


class DirectionalCycleCounter:
    """Positive speed means descending. Units: ROI heights per second.

    Counts a down/up/still sequence, with amplitude and duration checks.
    Count is a motion-cycle estimate, not a technique score. A short pause
    at the top is deliberately required by this baseline.
    """
    def __init__(self, options=None):
        self.options = options or DirectionalOptions()
        self.count = 0
        self.attempts = 0
        self.last_result = None
        self.last_end = float("-inf")
        self.reset()

    def reset(self):
        """Discard current temporal state while preserving session totals."""
        self.phase = "waiting"
        self.last_at = None
        self.last_valid_at = None
        self.speed = 0.0
        self.still_s = 0.0
        self.positive_s = 0.0
        self.negative_s = 0.0
        self.candidate_start = None
        self.pending_down = 0.0
        self.started_at = None
        self.down = 0.0
        self.up = 0.0
        self.issue = "Stand still briefly before starting."

    def arm(self):
        """User calibration declares the starting posture; no rep is awarded."""
        self.reset()
        self.phase = "ready"
        self.issue = "Armed after stillness calibration; start extended."

    def _finish(self, now, accepted, reason):
        self.attempts += 1
        self.count += int(accepted)
        self.last_result = {
            "attempt": self.attempts, "count": self.count,
            "accepted": accepted, "start_s": self.started_at,
            "end_s": now, "duration_s": now - self.started_at,
            "down_excursion": self.down, "up_excursion": self.up,
            "reason": reason,
        }
        self.last_end = now
        self.reset()
        self.issue = reason

    def update(self, speed, timestamp_s, *, valid=True, allowed=True):
        o = self.options
        now = float(timestamp_s)
        if not isfinite(now):
            return self.count
        previous = self.last_at
        if previous is not None and (now <= previous or now - previous > o.max_gap_s):
            if self.phase in ("descending", "ascending"):
                self._finish(now, False, "Frame timing interrupted; cycle discarded.")
            else:
                self.reset()
            self.last_at = now
            return self.count
        dt = 0.0 if previous is None else now - previous
        self.last_at = now
        valid = valid and speed is not None and isfinite(speed)
        if not allowed or not valid:
            self.speed = 0.0
            self.positive_s = self.negative_s = self.still_s = 0.0
            self.pending_down = 0.0
            self.candidate_start = None
            if not allowed:
                if self.phase in ("descending", "ascending"):
                    self._finish(now, False, "Exercise gate closed; cycle discarded.")
                else:
                    self.reset()
                self.issue = "Waiting for a stable, supported exercise label."
            elif (self.phase in ("descending", "ascending")
                  and self.last_valid_at is not None
                  and now - self.last_valid_at > o.missing_tolerance_s):
                self._finish(now, False, "Flow unavailable for too long; cycle discarded.")
            else:
                # Short missing intervals are tolerated, never integrated.
                # A single bad frame must not disarm an otherwise ready counter.
                if (self.phase == "ready" and self.last_valid_at is not None
                        and now - self.last_valid_at > o.missing_tolerance_s):
                    self.reset()
                self.issue = "Flow unavailable or direction ambiguous."
            return self.count
        recovering = (previous is not None and self.last_valid_at != previous)
        self.last_valid_at = now
        if recovering:
            dt = 0.0
        alpha = 1.0 if o.smoothing_tau_s == 0 else 1 - exp(-dt / o.smoothing_tau_s)
        self.speed += alpha * (float(speed) - self.speed)
        v = self.speed
        self.issue = ""
        if self.phase == "waiting":
            self.issue = "Waiting for stable stillness. Stand extended; press C to calibrate noise."
        if now - self.last_end < o.cooldown_s:
            return self.count
        still = abs(v) <= o.stop_speed
        self.still_s = self.still_s + dt if still else 0.0
        self.positive_s = self.positive_s + dt if v >= o.start_speed else 0.0
        self.negative_s = self.negative_s + dt if v <= -o.start_speed else 0.0
        if self.phase == "waiting":
            if self.still_s >= o.initial_still_s:
                self.phase = "ready"
                self.issue = "Ready: move down, then up, then pause at the top."
                self.positive_s = self.negative_s = 0.0
            return self.count
        if self.phase == "ready":
            if v >= o.start_speed:
                if self.candidate_start is None:
                    self.candidate_start = now - dt
                    self.pending_down = 0.0
                self.pending_down += v * dt
                if self.positive_s >= o.direction_hold_s:
                    self.phase = "descending"
                    self.started_at = self.candidate_start
                    self.down = self.pending_down
                    self.up = 0.0
            else:
                self.candidate_start = None
                self.pending_down = 0.0
            return self.count
        if now - self.started_at > o.max_cycle_s:
            self._finish(now, False, "Cycle timed out before completion.")
            return self.count
        if v >= o.stop_speed:
            self.down += v * dt
        elif v <= -o.stop_speed:
            self.up += -v * dt
        if self.phase == "descending":
            if self.negative_s >= o.direction_hold_s:
                if self.down < o.min_excursion:
                    self._finish(now, False, "Downward motion was too small.")
                else:
                    self.phase = "ascending"
                    self.positive_s = 0.0
            return self.count
        if self.positive_s >= o.direction_hold_s:
            self._finish(now, False, "Direction reversed before settling at the top.")
            return self.count
        if self.still_s >= o.finish_still_s:
            ratio = self.up / max(self.down, 1e-12)
            if now - self.started_at < o.min_cycle_s:
                self._finish(now, False, "Cycle was too short.")
            elif self.up < o.min_excursion or not o.min_return_ratio <= ratio <= o.max_return_ratio:
                self._finish(now, False, "Return motion was insufficient or unbalanced.")
            else:
                self._finish(now, True, "Directional motion cycle completed.")
        return self.count
