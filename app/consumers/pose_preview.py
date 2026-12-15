"""OpenCV consumer for pose.observation and pose.exercise events.

pose.exercise payload is a dict containing exercise, phase, features (angles/180
or None), count, completed_reps, counts_by_exercise, attempts, last_evaluation,
and tracking_issue.
The displayed evaluation belongs to the last finished attempt, not a live score.
"""
from math import isfinite

import cv2

BODY_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
    (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)


def preview_percent(result):
    """Hide small failed movements without changing the recorded DTW score."""
    coverage = result.get('coverage')
    if not result.get('accepted') and coverage is not None and coverage < 0.70:
        return None
    return result.get('percent')


class PosePreviewConsumer:
    def __init__(self, *, run_dir, mirror_preview=False, visibility=0.55,
                 max_age_s=0.5, window_name='WakeFlow - Pose and DTW'):
        self.mirror = mirror_preview
        self.visibility = visibility
        self.max_age_s = max_age_s
        self.window_name = window_name
        self.opened = False

    def render(self, context):
        """Return a decorated copy. Original frame is never mutated."""
        packet = context.packet
        image = packet.bgr.copy()
        if self.mirror:
            image = cv2.flip(image, 1)
        height, width = image.shape[:2]
        event = context.store.latest(
            'pose.observation', now_s=packet.timestamp_s, max_age_s=self.max_age_s,
        )
        state_event = context.store.latest(
            'pose.exercise', now_s=packet.timestamp_s, max_age_s=self.max_age_s,
        )
        state = state_event.payload if state_event is not None else None
        color = (100, 220, 130)
        if state is not None and state.get('features') is None:
            color = (80, 160, 255)
        elif state is not None and state.get('phase') == 'moving':
            color = (80, 220, 255)

        points = {}
        if event is not None:
            for index, point in enumerate(event.payload.landmarks):
                visible = point.visibility
                if (visible is None or not isfinite(visible) or visible < self.visibility
                        or not isfinite(point.x) or not isfinite(point.y)
                        or not 0 <= point.x <= 1 or not 0 <= point.y <= 1):
                    continue
                x = round(point.x * (width - 1))
                y = round(point.y * (height - 1))
                points[index] = (width - 1 - x if self.mirror else x, y)
            for a, b in BODY_CONNECTIONS:
                if a in points and b in points:
                    cv2.line(image, points[a], points[b], color, 2, cv2.LINE_AA)
            for position in points.values():
                cv2.circle(image, position, 3, color, -1, cv2.LINE_AA)
            if len(points) >= 4:
                xs, ys = zip(*points.values())
                cv2.rectangle(image,
                              (max(0, min(xs) - 12), max(0, min(ys) - 12)),
                              (min(width - 1, max(xs) + 12), min(height - 1, max(ys) + 12)),
                              color, 2)

        lines = ['Pose: detected' if points else 'Pose: tracking unavailable']
        if state is None:
            lines.append('Waiting for pose.exercise event')
        else:
            exercise = state['exercise']
            lines = [f"{exercise} | State: {state['phase']}"]
            totals = state.get('counts_by_exercise') or {exercise: state}
            names = {'squat': 'Squat', 'pushup': 'Push-up'}
            lines.extend(
                f"{names.get(name, name)} {counts['completed_reps']} Completed | "
                f"{counts['count']} Accepted"
                for name, counts in totals.items()
            )
            features = state.get('features')
            if features is not None:
                labels = ('Knee', 'Hip', 'Torso tilt') if exercise == 'squat' else ('Elbow', 'Shoulder', 'Body angle')
                lines.extend(f'{label}: {value * 180:.1f} deg' for label, value in zip(labels, features))
            else:
                if exercise != 'unknown':
                    lines.append('Required joints unavailable')
                issue = state.get('tracking_issue', '')
                if issue:
                    lines.append(issue)
            result = state.get('last_evaluation')
            if result is not None and state.get('phase') != 'moving':
                percent = preview_percent(result)
                score = f'{percent:.1f}% similar' if percent is not None else 'Not scored'
                status = ' | PASS' if result.get('accepted') else ''
                lines.append(f"Last attempt #{result['attempt']}: {score}{status}")
                lines.append(result['reason'])

        scale = max(0.3, min(0.6, width / 1100))
        spacing = max(15, round(30 * scale / 0.6))
        # Clip long diagnostics to the available width instead of drawing off screen.
        for index, text in enumerate(lines):
            y = 22 + index * spacing
            if y + 5 >= height:
                break
            while text and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > width - 20:
                text = text[:-1]
            text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            cv2.rectangle(image, (6, y - spacing + 4), (min(width - 1, text_width + 14), y + 5), (20, 20, 20), -1)
            cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 1, cv2.LINE_AA)
        return image

    def process(self, context):
        cv2.imshow(self.window_name, self.render(context))
        self.opened = True

    def close(self):
        if self.opened:
            cv2.destroyWindow(self.window_name)
            self.opened = False
