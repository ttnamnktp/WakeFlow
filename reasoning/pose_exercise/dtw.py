"""DTW helpers ported from WakeFlow dtw.js. Features are angles / 180."""
from math import ceil, floor, inf, isfinite, sqrt


def valid_feature(features):
    return (
        isinstance(features, (list, tuple)) and len(features) == 3
        and all(isinstance(v, (int, float)) and isfinite(v) and 0 <= v <= 1 for v in features)
    )


def distance(a, b):
    """Root mean square difference across the three feature dimensions."""
    return sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / len(a))


def resample(sequence, points=32):
    """Linear interpolation by sample index, matching the JavaScript version."""
    if (
        len(sequence) < 2 or not all(valid_feature(f) for f in sequence)
        or not isinstance(points, int) or points < 2
    ):
        raise ValueError('Invalid feature sequence or resampling point count')
    result = []
    for index in range(points):
        position = index * (len(sequence) - 1) / (points - 1)
        low = floor(position)
        high = min(len(sequence) - 1, low + 1)
        result.append(tuple(
            value + (sequence[high][dimension] - value) * (position - low)
            for dimension, value in enumerate(sequence[low])
        ))
    return result


def dtw_distance(a, b, band=None, weights=None):
    """Mean local distance along a minimum cumulative-cost banded DTW path.

    Tie priority matches JavaScript: diagonal, vertical, horizontal.
    The path minimizes cumulative cost before dividing by its length.
    """
    if not a or not b or not all(valid_feature(f) for f in (*a, *b)):
        return inf
    if band is None:
        band = max(4, ceil(max(len(a), len(b)) * 0.25))
    if not isinstance(band, int) or band < 0:
        raise ValueError('band must be a nonnegative integer')
    band = max(band, abs(len(a) - len(b)))
    costs = [[inf] * (len(b) + 1) for _ in range(len(a) + 1)]
    lengths = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    costs[0][0] = 0.0
    for i in range(1, len(a) + 1):
        for j in range(max(1, i - band), min(len(b), i + band) + 1):
            previous = (i - 1, j - 1)
            for candidate in ((i - 1, j), (i, j - 1)):
                if costs[candidate[0]][candidate[1]] < costs[previous[0]][previous[1]]:
                    previous = candidate
            row, column = previous
            if weights is None:
                local_cost = distance(a[i - 1], b[j - 1])
            else:
                local_cost = sqrt(sum(
                    weight * (left - right) ** 2
                    for weight, left, right in zip(weights, a[i - 1], b[j - 1])
                ))

            costs[i][j] = local_cost + costs[row][column]
            lengths[i][j] = lengths[row][column] + 1
    return costs[-1][-1] / (lengths[-1][-1] or 1)


def motion_range(sequence, dimension=0):
    values = [features[dimension] for features in sequence]
    return max(values) - min(values)
