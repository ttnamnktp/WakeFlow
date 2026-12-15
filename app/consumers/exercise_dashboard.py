"""One-window OpenCV exercise dashboard (Stage 4 only).

The two prominent exercise cards show only DTW-accepted repetitions, not
completed or attempted repetitions. Reads FrameContext.packet and SignalEvents
without modifying them. The clickable
RESET COUNTS button starts a new dashboard session using count baselines; it does
not reset the ExerciseRouter, affect DTW, or rewrite logged events.
"""
from __future__ import annotations

import subprocess
from math import isfinite, sin
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

from app.consumers.interface import FrameContext
from app.consumers.pose_preview import BODY_CONNECTIONS, preview_percent

# BGR (OpenCV)
BACKGROUND = (21, 22, 27)
PANEL_BG = (29, 32, 40)
CARD_BG = (39, 43, 53)
TEXT = (247, 247, 248)
MUTED = (167, 174, 185)
GREEN = (124, 219, 118)
YELLOW = (85, 200, 251)
DIVIDER = (65, 69, 78)
BUTTON_BG = (74, 67, 117)  # subtle purple/maroon
BUTTON_HOVER = (95, 78, 144)
BUTTON_BORDER = (129, 111, 178)


def _short_text(text: Any, max_width: int, scale: float, thickness: int = 1) -> str:
    """Clip text to the usable width; OpenCV's Hershey font is ASCII-only."""
    value = str(text).encode('ascii', errors='replace').decode('ascii')
    if max_width <= 0:
        return ''
    if cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] <= max_width:
        return value
    suffix = '...'
    while value and cv2.getTextSize(value + suffix, cv2.FONT_HERSHEY_SIMPLEX,
                                    scale, thickness)[0][0] > max_width:
        value = value[:-1]
    return value + suffix if value else ''


def _text(image: np.ndarray, text: Any, x: int, y: int, *,
          scale: float = 0.6, color=TEXT, thickness: int = 1,
          max_width: int | None = None):
    if max_width is not None:
        text = _short_text(text, max_width, scale, thickness)
    cv2.putText(image, str(text), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def _card(image: np.ndarray, x1: int, y1: int, x2: int, y2: int):
    cv2.rectangle(image, (x1, y1), (x2, y2), CARD_BG, thickness=-1)
    cv2.rectangle(image, (x1, y1), (x2, y2), DIVIDER, thickness=1)


def _get(payload: Any, name: str, default=None):
    if isinstance(payload, Mapping):
        return payload.get(name, default)
    return getattr(payload, name, default)


def _read_counts(state: Mapping | None) -> tuple[int | None, int | None, dict]:
    """Completed and accepted reps are different counters; never conflate them."""
    if not isinstance(state, Mapping):
        return None, None, {}
    grouped = state.get('counts_by_exercise')
    if isinstance(grouped, Mapping) and grouped:
        completed, accepted, details = 0, 0, {}
        for name, counter in grouped.items():
            if not isinstance(counter, Mapping):
                continue
            done = int(counter.get('completed_reps') or 0)
            valid = int(counter.get('count') or 0)
            details[str(name)] = (done, valid)
            completed += done
            accepted += valid
        if details:
            return completed, accepted, details
    return (int(state.get('completed_reps') or 0),
            int(state.get('count') or 0),
            {str(state.get('exercise', 'unknown')): (
                int(state.get('completed_reps') or 0),
                int(state.get('count') or 0),
            )})


def _exercise_counts(details: Mapping[str, tuple[int, int]], exercise: str) -> tuple[int, int]:
    """Return (completed, accepted) for one exercise from the router's counters."""
    expected = {'squat': {'squat', 'squats'},
                'pushup': {'pushup', 'pushups'}}[exercise]
    for key, counts in details.items():
        normal = ''.join(ch for ch in str(key).lower() if ch.isalnum())
        if normal in expected:
            return counts
    return 0, 0


class ExerciseDashboardConsumer:
    """Left: uncluttered video + pose; right: large live workout metrics."""

    def __init__(self, *, run_dir: Path,
                 mirror_preview: bool = False,
                 show_pose: bool = True,
                 milestone_sound: bool = False,
                 show_bbox: bool = False,
                 visibility: float = 0.55,
                 max_age_pose_s: float = 0.5,
                 max_age_action_s: float = 3.0,
                 action_topic: str = 'action.kinetics_s2',
                 pose_topic: str = 'pose.observation',
                 exercise_topic: str = 'pose.exercise',
                 canvas_width: int = 1360,
                 canvas_height: int = 720,
                 panel_width: int = 440,
                 window_name: str = 'WakeFlow - Live Dashboard'):
        if canvas_width < 1000 or canvas_height < 720 or not 380 <= panel_width <= canvas_width - 500:
            raise ValueError('Dashboard canvas too small: use >=1000x720 and a panel >=380px')
        self.mirror_preview = bool(mirror_preview)
        self.show_pose = bool(show_pose)
        self.show_bbox = bool(show_bbox)
        self.visibility = float(visibility)
        self.max_age_pose_s = float(max_age_pose_s)
        self.max_age_action_s = float(max_age_action_s)
        self.action_topic = action_topic
        self.pose_topic = pose_topic
        self.exercise_topic = exercise_topic
        self.width = int(canvas_width)
        self.height = int(canvas_height)
        self.panel_width = int(panel_width)
        self.window_name = window_name
        self.opened = False
        self.milestone_sound = milestone_sound
        self._milestone = 0
        self._reward_start = None
        # Counters inside ExerciseRouter remain cumulative. Baselines implement
        # "reps since the last click" without coupling Stage 4 to Stage 3.
        self._count_baseline: dict[str, tuple[int, int]] = {}
        self._last_raw_counts: dict[str, tuple[int, int]] = {}
        self._reset_hovered = False

    def _reset_button_rect(self) -> tuple[int, int, int, int]:
        """Clickable area in the dashboard image's pixel coordinates."""
        right = self.width - 22
        return right - 169, 656, right, 707

    def reset_counts(self) -> None:
        """Start a new *displayed* session, preserving internal counters/logs."""
        self._count_baseline = dict(self._last_raw_counts)
        self._milestone = 0
        self._reward_start = None

    def _render_progress(self, canvas, total, packet):
        now = packet.timestamp_s
        pane = self.width - self.panel_width
        reached = total // 5 * 5
        if reached != self._milestone:
            self._reward_start = now if reached > self._milestone else None
            self._milestone = reached
        elapsed = now - self._reward_start if self._reward_start is not None else float('inf')
        if 0 <= elapsed < 2.5:
            # Keep the central camera area clear while confetti falls at the edges.
            cv2.rectangle(canvas, (0, 0), (pane - 1, 64), (66, 47, 42), -1)
            bounce = round(6 * sin(min(1, elapsed / 0.4) * np.pi))
            _text(canvas, 'Good Job!', pane // 2 - 174, 45 - bounce,
                  scale=1.15, color=YELLOW, thickness=3)
            _text(canvas, f'{reached} REPS', pane // 2 + 38, 42,
                  scale=0.76, color=GREEN, thickness=2)
            for i in range(52):
                t = elapsed - (i % 13) * 0.065
                if t < 0:
                    continue
                x = 24 + i * 37 % 98 + round(14 * sin(6 * t + i))
                if i % 2:
                    x = pane - x
                y = 70 + round((135 + i % 7 * 34) * t + 125 * t * t)
                if y < self.height - 26:
                    dx = round(6 * sin(i + t * 9))
                    cv2.line(canvas, (x, y), (x + dx, y + 6),
                             (GREEN, YELLOW, (255, 155, 204))[i % 3], 3, cv2.LINE_AA)
            return

        _text(canvas, 'LIVE CAMERA', 28, 40, scale=0.66, color=MUTED, thickness=2)
        left = pane - 258
        if pane >= 720:
            _text(canvas, f'Frame {packet.frame_id}   |   {now:.1f}s',
                  225, 40, scale=0.48, color=MUTED, max_width=left - 240)
        _text(canvas, f'{total} / {reached + 5} REPS', left, 25, scale=0.48, thickness=1)
        for i in range(5):
            x = left + 47 * i
            cv2.rectangle(canvas, (x, 36), (x + 40, 43),
                          GREEN if i < total % 5 else DIVIDER, -1)

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        x1, y1, x2, y2 = self._reset_button_rect()
        inside = x1 <= x <= x2 and y1 <= y <= y2
        if event == cv2.EVENT_MOUSEMOVE:
            self._reset_hovered = inside
        elif event == cv2.EVENT_LBUTTONDOWN and inside:
            self.reset_counts()

    def _session_counts(self, details: Mapping[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
        """Clamp at 0, and gracefully handle a new upstream counter epoch."""
        result = {}
        for key in ('squat', 'pushup'):
            raw = _exercise_counts(details, key)
            baseline = self._count_baseline.get(key, (0, 0))
            if raw[0] < baseline[0] or raw[1] < baseline[1]:
                # Upstream counter was reset externally. Do not retain an old baseline.
                self._count_baseline[key] = (0, 0)
                baseline = (0, 0)
            result[key] = (max(0, raw[0] - baseline[0]),
                           max(0, raw[1] - baseline[1]))
        return result

    def _render_camera(self, canvas: np.ndarray, context: FrameContext,
                       pose_event) -> bool:
        """Letterbox BGR frame while preserving aspect ratio; overlay the person box and skeleton."""
        pane_w = self.width - self.panel_width
        top, bottom = 65, self.height - 18
        target_w, target_h = pane_w - 28, bottom - top
        source = context.packet.bgr
        h, w = source.shape[:2]
        if not h or not w:
            return False
        factor = min(target_w / w, target_h / h)
        new_w, new_h = max(1, round(w * factor)), max(1, round(h * factor))
        x = (pane_w - new_w) // 2
        y = top + (target_h - new_h) // 2
        frame = cv2.resize(source, (new_w, new_h), interpolation=(
            cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR))
        if self.mirror_preview:
            frame = cv2.flip(frame, 1)
        canvas[y:y + new_h, x:x + new_w] = frame

        if pose_event is None or not (self.show_pose or self.show_bbox):
            return False
        landmarks = _get(pose_event.payload, 'landmarks') or []
        points = {}
        for i, point in enumerate(landmarks):
            try:
                visibility = _get(point, 'visibility')
                px, py = float(_get(point, 'x')), float(_get(point, 'y'))
                if (visibility is not None and (not isfinite(float(visibility)) or
                    float(visibility) < self.visibility)):
                    continue
                if not (isfinite(px) and isfinite(py) and 0 <= px <= 1 and 0 <= py <= 1):
                    continue
            except (TypeError, ValueError):
                continue
            xx = round(px * (new_w - 1))
            if self.mirror_preview:
                xx = new_w - 1 - xx
            points[i] = (x + xx, y + round(py * (new_h - 1)))
        if self.show_bbox and len(points) >= 4:
            xs, ys = zip(*points.values())
            left, right = min(xs), max(xs)
            upper, lower = min(ys), max(ys)
            if right > left and lower > upper:
                pad = max(8, round(0.10 * max(right - left, lower - upper)))
                camera = canvas[y:y + new_h, x:x + new_w]
                cv2.rectangle(camera,
                              (max(0, left - x - pad), max(0, upper - y - pad)),
                              (min(new_w - 1, right - x + pad), min(new_h - 1, lower - y + pad)),
                              YELLOW, 2, cv2.LINE_AA)
        if not self.show_pose:
            return len(points) >= 4
        for a, b in BODY_CONNECTIONS:
            if a in points and b in points:
                cv2.line(canvas, points[a], points[b], GREEN, 3, cv2.LINE_AA)
        for p in points.values():
            cv2.circle(canvas, p, 4, GREEN, -1, cv2.LINE_AA)
        return len(points) >= 4

    def render(self, context: FrameContext) -> np.ndarray:
        """Updates dashboard state and returns a fresh BGR image. Never modifies the input frame."""
        canvas = np.empty((self.height, self.width, 3), dtype=np.uint8)
        canvas[:] = BACKGROUND
        pane_w = self.width - self.panel_width
        canvas[:, pane_w:] = PANEL_BG

        packet = context.packet
        action_event = context.store.latest(self.action_topic,
                                            now_s=packet.timestamp_s,
                                            max_age_s=self.max_age_action_s)
        pose_event = context.store.latest(self.pose_topic,
                                          now_s=packet.timestamp_s,
                                          max_age_s=self.max_age_pose_s)
        # Count/evaluation state is persistent: retain it when there is no event
        # in the current frame (e.g. between repetitions or during Idle).
        state_event = context.store.latest(self.exercise_topic)
        state = state_event.payload if state_event is not None else None
        if not isinstance(state, Mapping):
            state = None

        tracked = self._render_camera(canvas, context, pose_event)

        p = pane_w
        left, right = p + 22, self.width - 22
        content_w = right - left
        _text(canvas, 'WAKEFLOW', left, 46, scale=1.00, thickness=2)
        _text(canvas, 'LIVE WORKOUT DASHBOARD', left, 77, scale=0.48, color=MUTED)
        cv2.circle(canvas, (right - 10, 48), 6, GREEN if tracked else YELLOW, -1)
        cv2.line(canvas, (left, 98), (right, 98), DIVIDER, 1)

        action = _get(action_event.payload, 'predicted_class') if action_event else None
        confidence = _get(action_event.payload, 'confidence') if action_event else None
        if not action:
            action = 'Warming up'
        alias = {'squat': 'SQUAT', 'pushup': 'PUSH-UP', 'push-up': 'PUSH-UP',
                 'idle': 'IDLE', 'none': 'IDLE'}
        action_str = alias.get(str(action).lower(), str(action).upper())
        action_color = GREEN if action_str in ('SQUAT', 'PUSH-UP') else YELLOW
        _card(canvas, left, 116, right, 256)
        cv2.rectangle(canvas, (left, 116), (left + 5, 256), action_color, -1)
        _text(canvas, 'CURRENT ACTION', left + 18, 147, scale=0.54, color=MUTED)
        _text(canvas, action_str, left + 18, 209, scale=1.36, thickness=3,
              color=action_color, max_width=content_w - 35)
        if isinstance(confidence, (int, float)) and isfinite(confidence):
            conf_str = f'Classifier confidence: {confidence * 100:.0f}%' if 0 <= confidence <= 1 else f'Confidence: {confidence:.1f}'
        else:
            conf_str = 'Classifier confidence: --'
        _text(canvas, conf_str, left + 18, 240, scale=0.48, color=MUTED,
              max_width=content_w - 38)

        _, _, details = _read_counts(state)
        if state is not None:
            self._last_raw_counts = {
                key: _exercise_counts(details, key) for key in ('squat', 'pushup')
            }
        session_details = self._session_counts(details) if state is not None else {}
        total = sum(valid for _, valid in session_details.values())
        self._render_progress(canvas, total, packet)
        mid_gap = 14
        half = (content_w - mid_gap) // 2
        cards = ((left, left + half), (left + half + mid_gap, right))
        for x1, x2 in cards:
            _card(canvas, x1, 274, x2, 431)
        # Only accepted repetitions are displayed, separated by exercise.
        # Completed/attempted counts remain internal to the reasoning modules.
        for (x1, x2), key, heading in zip(cards, ('squat', 'pushup'),
                                          ('SQUATS', 'PUSH-UPS')):
            _, valid = session_details.get(key, (0, 0))
            display_valid = str(valid) if state is not None else '--'
            _text(canvas, heading, x1 + 14, 304, scale=0.56,
                  color=MUTED, thickness=2, max_width=x2 - x1 - 28)
            _text(canvas, display_valid, x1 + 14, 389, scale=2.2,
                  thickness=3, color=GREEN, max_width=x2 - x1 - 28)
            _text(canvas, 'ACCEPTED REPS', x1 + 14, 415,
                  scale=0.45, color=MUTED, max_width=x2 - x1 - 28)

        _card(canvas, left, 449, right, 614)
        _text(canvas, 'LAST DTW EVALUATION', left + 16, 479, scale=0.52, color=MUTED)
        last_eval = state.get('last_evaluation') if state is not None else None
        if not isinstance(last_eval, Mapping) or state.get('phase') == 'moving':
            _text(canvas, '--', left + 16, 556, scale=1.92, thickness=3)
            _text(canvas, 'Waiting for a completed attempt', left + 16, 586,
                  scale=0.47, color=MUTED, max_width=content_w - 30)
        else:
            percent = preview_percent(last_eval)
            if isinstance(percent, (float, int)) and isfinite(percent):
                score = f'{percent:.1f}%'
            else:
                score = '--'
            _text(canvas, score, left + 16, 551, scale=1.68, thickness=3,
                  max_width=220)
            if last_eval.get('accepted'):
                _text(canvas, 'PASS', right - 148, 540, scale=0.59,
                      thickness=2, color=GREEN, max_width=133)
            attempt = last_eval.get('attempt', '?')
            reason = last_eval.get('reason') or 'No evaluation reason provided'
            _text(canvas, f'Attempt #{attempt}: {reason}', left + 16, 591,
                  scale=0.43, color=MUTED, max_width=content_w - 28)

        phase = state.get('phase', '--') if state is not None else '--'
        _text(canvas, f'PHASE: {str(phase).upper()}', left, 642,
              scale=0.49, color=TEXT, max_width=240)
        _text(canvas, 'POSE OK' if tracked else 'POSE WAITING', right - 155, 642,
              scale=0.45, color=GREEN if tracked else YELLOW,
              max_width=150)
        _text(canvas, 'COUNTS SINCE LAST RESET', left, 665,
              scale=0.42, color=MUTED, max_width=content_w - 177)
        inf_ms = _get(action_event.payload, 'inference_ms') if action_event else None
        latency = f'{float(inf_ms):.0f} ms' if isinstance(inf_ms, (int, float)) and isfinite(inf_ms) else '--'
        _text(canvas, f'INFERENCE: {latency}', left, 692, scale=0.46,
              color=MUTED, max_width=content_w - 177)

        x1, y1, x2, y2 = self._reset_button_rect()
        cv2.rectangle(canvas, (x1, y1), (x2, y2),
                      BUTTON_HOVER if self._reset_hovered else BUTTON_BG, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BUTTON_BORDER, 2)
        label = 'RESET COUNTS'
        size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.53, 2)[0]
        _text(canvas, label, (x1 + x2 - size[0]) // 2,
              (y1 + y2 + size[1]) // 2, scale=0.53, thickness=2)
        return canvas

    def process(self, context: FrameContext) -> None:
        previous = self._milestone
        rendered = self.render(context)
        if self.milestone_sound and self._milestone > previous:
            try:
                subprocess.Popen(['/usr/bin/afplay', '/System/Library/Sounds/Hero.aiff'])
            except OSError:
                self.milestone_sound = False
        if not self.opened:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window_name, self.width, self.height)
            cv2.setMouseCallback(self.window_name, self._on_mouse)
            self.opened = True
        cv2.imshow(self.window_name, rendered)

    def close(self) -> None:
        if self.opened:
            cv2.destroyWindow(self.window_name)
            self.opened = False
