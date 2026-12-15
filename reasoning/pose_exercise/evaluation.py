"""WakeFlow reference similarity score, matching evaluation.js.

The percentage is an experimental similarity index. Input angles must be
normalized by 180 and use the same feature extraction for both sequences.
"""
from math import exp, floor, isfinite

from .dtw import dtw_distance, motion_range, resample


def evaluate_attempt(sequence, reference, *, resample_points=32, distance_scale=0.10, weights=None):
    """Return percent, distance and primary-angle motion coverage.

    Defaults make this directly compatible with EvaluatedCounter.evaluator.
    """
    if not isfinite(distance_scale) or distance_scale <= 0:
        raise ValueError('distance_scale must be finite and positive')
    actual = resample(sequence, resample_points)
    expected = resample(reference, resample_points)
    distance = dtw_distance(actual, expected, weights=weights)
    reference_range = motion_range(expected)
    coverage = min(1.0, motion_range(actual) / max(0.001, reference_range))
    score = max(0.0, min(
        100.0,
        100.0 * exp(-0.5 * (distance / distance_scale) ** 2),
    ))
    # JavaScript Math.round for nonnegative numbers (Python round uses ties-to-even).
    percent = floor(score * 10 + 0.5) / 10
    return dict(percent=percent, distance=distance, coverage=coverage)