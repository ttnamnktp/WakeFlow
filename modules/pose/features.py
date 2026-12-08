"""World-3D movement features ported from WakeFlow features.js (version 2).

Input: PoseObservation from mediapipe_adapter.py; timestamp_s in seconds.
Output: three smoothed angles divided by 180, or None on invalid tracking.
Squat: knee, hip, torso-to-camera-up. Pushup: elbow, shoulder, body alignment.
Camera-up assumes a level camera, as in the JavaScript implementation.
"""
from math import acos, degrees, expm1, isfinite, log1p, sqrt

FEATURE_VERSION = 2
SIDES = {
    'left': dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27),
    'right': dict(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28),
}


def joint_angle_3d(a, b, c):
    """Angle ABC in degrees. Points expose x/y/z attributes."""
    if not all(
        point is not None and all(isfinite(getattr(point, axis)) for axis in 'xyz')
        for point in (a, b, c)
    ):
        return float('nan')
    u = [getattr(a, axis) - getattr(b, axis) for axis in 'xyz']
    v = [getattr(c, axis) - getattr(b, axis) for axis in 'xyz']
    norm = sqrt(sum(x * x for x in u)) * sqrt(sum(x * x for x in v))
    if norm <= 1e-10:
        return float('nan')
    cosine = sum(x * y for x, y in zip(u, v)) / norm
    return degrees(acos(max(-1.0, min(1.0, cosine))))


def torso_tilt(shoulder, hip):
    """Angle between hip->shoulder and the negative camera Y axis."""
    vector = [getattr(shoulder, axis) - getattr(hip, axis) for axis in 'xyz']
    norm = sqrt(sum(value * value for value in vector))
    if norm <= 1e-10:
        return float('nan')
    return degrees(acos(max(-1.0, min(1.0, -vector[1] / norm))))


class FeatureExtractor:
    def __init__(self, exercise, *, smoothing=0.4, visibility=0.55):
        if exercise not in ('squat', 'pushup'):
            raise ValueError('exercise must be squat or pushup')
        if not 0 < smoothing <= 1 or not 0 <= visibility <= 1:
            raise ValueError('Require 0 < smoothing <= 1 and 0 <= visibility <= 1')
        self.exercise = exercise
        self.smoothing = smoothing
        self.visibility = visibility
        self.side = None
        self.previous = None
        self.previous_at = None
        self.last_issue = ''
        self.diagnostics = {'space': 'world3d'}

    def extract(self, observation, timestamp_s=None):
        if timestamp_s is not None and not isfinite(timestamp_s):
            raise ValueError('timestamp_s must be finite or None')
        landmarks = observation.landmarks
        world = observation.world_landmarks
        if not world:
            return self._missing('3D pose unavailable')
        names = (
            ('shoulder', 'hip', 'knee', 'ankle') if self.exercise == 'squat'
            else ('shoulder', 'elbow', 'wrist', 'hip', 'ankle')
        )
        candidates, missing = [], []
        for side, indices in SIDES.items():
            points = {}
            confidence = 1.0
            for name in names:
                index = indices[name]
                point = world[index] if index < len(world) else None
                visible = landmarks[index].visibility if index < len(landmarks) else None
                if visible is None and point is not None:
                    visible = point.visibility
                if (
                    point is None or visible is None or not isfinite(visible)
                    or visible < self.visibility
                    or not all(isfinite(getattr(point, axis)) for axis in 'xyz')
                ):
                    missing.append(f'{side} {name}')
                    continue
                points[name] = point
                confidence = min(confidence, visible)
            if len(points) != len(names):
                continue
            p = points
            if self.exercise == 'squat':
                angles = (
                    joint_angle_3d(p['hip'], p['knee'], p['ankle']),
                    joint_angle_3d(p['shoulder'], p['hip'], p['knee']),
                    torso_tilt(p['shoulder'], p['hip']),
                )
            else:
                angles = (
                    joint_angle_3d(p['shoulder'], p['elbow'], p['wrist']),
                    joint_angle_3d(p['elbow'], p['shoulder'], p['hip']),
                    joint_angle_3d(p['shoulder'], p['hip'], p['ankle']),
                )
            if all(isfinite(value) for value in angles):
                candidates.append((side, confidence, angles))
        total = sum(confidence for _, confidence, _ in candidates)
        if not candidates or total <= 0:
            return self._missing('Low-confidence / missing joints: ' + ', '.join(missing))
        raw = tuple(
            sum(confidence * angles[i] for _, confidence, angles in candidates) / total / 180
            for i in range(3)
        )
        elapsed_ms = 100.0
        if timestamp_s is not None and self.previous_at is not None:
            elapsed_ms = max(1.0, min(450.0, (timestamp_s - self.previous_at) * 1000))
        alpha = 1.0 if self.smoothing == 1 else -expm1(log1p(-self.smoothing) * elapsed_ms / 100)
        features = raw if self.previous is None else tuple(
            old + alpha * (new - old) for old, new in zip(self.previous, raw)
        )
        self.previous = features
        self.previous_at = timestamp_s
        self.side = '+'.join(side for side, _, _ in candidates)
        self.last_issue = ''
        self.diagnostics = {
            'space': 'world3d', 'sides': self.side,
            'raw_degrees': tuple(value * 180 for value in raw),
            'degrees': tuple(value * 180 for value in features),
        }
        return features

    def _missing(self, issue):
        self.last_issue = issue
        self.diagnostics = {'space': 'world3d', 'issue': issue}
        return None

    def reset(self):
        self.previous = None
        self.previous_at = None


def draw_squat_debug(frame, observation, diagnostics, label):
    """Overlay the contributing sides and the raw and smoothed 3D angles."""
    import cv2

    output = frame.copy()
    height, width = output.shape[:2]
    landmarks = observation.landmarks
    sides = diagnostics.get("sides", "").split("+")

    for side, color in (("left", (0, 220, 0)), ("right", (0, 160, 255))):
        if side not in sides:
            continue
        indices = [SIDES[side][name] for name in ("shoulder", "hip", "knee", "ankle")]
        if max(indices) >= len(landmarks):
            continue
        points = []
        for index in indices:
            point = landmarks[index]
            if not all(isfinite(value) for value in (point.x, point.y)):
                break
            points.append((round(point.x * width), round(point.y * height)))
        if len(points) != len(indices):
            continue
        for pixel in points:
            cv2.circle(output, pixel, 5, color, -1)
        for first, second in zip(points, points[1:]):
            cv2.line(output, first, second, color, 3)

    lines = [f"{label} | sides: {diagnostics.get('sides', '-')}"]
    for key, name in (("raw_degrees", "Raw 3D"), ("degrees", "Smoothed 3D")):
        angles = diagnostics.get(key)
        if angles is not None:
            knee, hip, torso = angles
            lines.append(f"{name}: knee={knee:.1f} hip={hip:.1f} torso={torso:.1f}")
    for index, text in enumerate(lines):
        origin = (12, 26 + index * 24)
        cv2.putText(output, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(output, text, origin, cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return output
