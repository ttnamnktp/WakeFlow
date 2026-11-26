"""Temporal rep segmentation ported from evaluated_counter.js.

Features are three angles divided by 180. All times are seconds.
count = DTW-accepted reps; completed_reps = full cycles, regardless of score.
Without evaluator, full cycles are reported as unscored (accepted=None).
Evaluator contract: evaluator(sequence, reference) -> dict with percent,
optionally distance and coverage. Configure its DTW scale externally.
"""
from dataclasses import dataclass
from math import isfinite


def valid_feature(features):
    return (
        features is not None and len(features) == 3
        and all(isfinite(value) and 0 <= value <= 1 for value in features)
    )


@dataclass(frozen=True)
class CounterOptions:
    pass_percent: float = 75.0
    sample_s: float = 0.100
    max_gap_s: float = 0.450
    missing_tolerance_s: float = 0.350
    max_duration_s: float = 8.0
    min_duration_s: float = 0.8
    cooldown_s: float = 0.5
    departure: float = 0.06
    return_tolerance: float = 0.05
    start_tolerance: float = 0.12
    stable_frames: int = 2

    def __post_init__(self):
        numbers = (self.pass_percent, self.sample_s, self.max_gap_s,
                   self.missing_tolerance_s, self.max_duration_s,
                   self.min_duration_s, self.cooldown_s, self.departure,
                   self.return_tolerance, self.start_tolerance)
        if not all(isfinite(value) for value in numbers):
            raise ValueError('Counter options must be finite')
        if not 0 <= self.pass_percent <= 100:
            raise ValueError('pass_percent must be between 0 and 100')
        if not 0 < self.sample_s <= self.max_gap_s:
            raise ValueError('Require 0 < sample_s <= max_gap_s')
        if not 0 < self.min_duration_s <= self.max_duration_s:
            raise ValueError('Invalid duration limits')
        if self.missing_tolerance_s < 0 or self.cooldown_s < 0:
            raise ValueError('Missing tolerance and cooldown must be nonnegative')
        if not 0 < self.departure <= 1 or not 0 <= self.return_tolerance <= 1 or not 0 <= self.start_tolerance <= 1:
            raise ValueError('Invalid normalized angle thresholds')
        if not isinstance(self.stable_frames, int) or self.stable_frames < 1:
            raise ValueError('stable_frames must be a positive integer')


class EvaluatedCounter:
    def __init__(self, exercise, reference_features, *, evaluator=None, options=None):
        if exercise not in ('squat', 'pushup'):
            raise ValueError('exercise must be squat or pushup')
        self.reference = tuple(tuple(frame) for frame in reference_features)
        if len(self.reference) < 2 or not all(valid_feature(f) for f in self.reference):
            raise ValueError('Reference requires at least two valid feature samples')
        self.exercise = exercise
        self.evaluator = evaluator
        self.options = options if options is not None else CounterOptions()
        self.count = 0
        self.completed_reps = 0
        self.attempts = 0
        self.last_evaluation = None
        self.last_end = float('-inf')
        self.standing_override = None
        self.reset()

    def reset(self):
        """Reset tracking state, preserving counts, last report and calibration."""
        self.phase = 'waiting'
        self.buffer = []
        self.last_at = None
        self.last_sample = None
        self.last_valid_at = None
        self.streak = 0
        self.anchor = None

    def set_starting_posture(self, features):
        if not valid_feature(features):
            raise ValueError('Show all required joints before calibration')
        self.standing_override = tuple(features)
        self.reset()

    def diagnostics(self, features=None):
        start = self.anchor[0] if self.anchor else (self.standing_override or self.reference[0])
        return dict(
            phase=self.phase,
            primary_angle_deg=features[0] * 180 if valid_feature(features) else None,
            reference_angle_deg=self.reference[0][0] * 180,
            starting_angle_deg=start[0] * 180,
            bend_below_deg=(start[0] - self.options.departure) * 180,
            return_above_deg=(start[0] - self.options.return_tolerance) * 180,
            samples=len(self.buffer),
        )

    def _report(self, reason=None):
        sequence = tuple(features for features, _ in self.buffer)
        completed = reason is None
        result = dict(percent=None, distance=None, coverage=None)
        accepted = None
        if completed and self.evaluator is not None:
            scores = self.evaluator(sequence, self.reference)
            percent = scores.get('percent')
            if percent is None or not isfinite(percent) or not 0 <= percent <= 100:
                raise ValueError('Evaluator must return a finite percent from 0 to 100')
            result.update({key: scores.get(key) for key in result})
            accepted = percent >= self.options.pass_percent
            reason = ('Reference similarity reached the target.' if accepted
                      else 'Similarity below the target.')
        elif completed:
            reason = 'Rep completed; DTW evaluator not connected.'
        else:
            accepted = False
        self.completed_reps += int(completed)
        self.count += int(accepted is True)
        self.attempts += 1
        self.last_evaluation = dict(
            **result, accepted=accepted, completed=completed,
            attempt=self.attempts, count=self.count,
            completed_reps=self.completed_reps, reason=reason,
            sequence=sequence,
        )
        self.last_end = self.last_at if self.last_at is not None else self.last_end
        self.reset()

    def update(self, features, timestamp_s):
        if not isfinite(timestamp_s):
            return self.count
        o = self.options
        if self.last_at is not None and (
            timestamp_s <= self.last_at or timestamp_s - self.last_at > o.max_gap_s
        ):
            if self.phase == 'moving':
                self._report('Tracking interrupted. This attempt was not counted.')
            else:
                self.reset()
        self.last_at = timestamp_s
        if not valid_feature(features):
            self.streak = 0
            if self.last_valid_at is not None and timestamp_s - self.last_valid_at <= o.missing_tolerance_s:
                return self.count
            if self.phase == 'moving':
                self._report('Required joints were lost for too long. Insufficient data to score.')
            else:
                self.reset()
            return self.count
        features = tuple(features)
        self.last_valid_at = timestamp_s
        if timestamp_s - self.last_end < o.cooldown_s:
            return self.count
        if self.last_sample is not None and timestamp_s - self.last_sample < o.sample_s:
            return self.count
        self.last_sample = timestamp_s
        start = self.standing_override or self.reference[0]
        if self.phase == 'waiting':
            self.streak = self.streak + 1 if abs(features[0] - start[0]) <= o.start_tolerance else 0
            if self.streak >= o.stable_frames:
                self.phase = 'ready'
                self.anchor = (features, timestamp_s)
                self.streak = 0
            return self.count
        if self.phase == 'ready':
            if self.anchor[0][0] - features[0] >= o.departure:
                self.phase = 'moving'
                self.buffer = [self.anchor, (features, timestamp_s)]
                self.streak = 0
            elif features[0] >= self.anchor[0][0]:
                self.anchor = (features, timestamp_s)
            return self.count
        self.buffer.append((features, timestamp_s))
        duration = timestamp_s - self.buffer[0][1]
        if duration > o.max_duration_s:
            self._report('Attempt timed out before returning to the start posture.')
            return self.count
        returned = features[0] >= self.anchor[0][0] - o.return_tolerance
        self.streak = self.streak + 1 if returned else 0
        if self.streak >= o.stable_frames:
            self._report('Movement was too short to evaluate reliably.' if duration < o.min_duration_s else None)
        return self.count
