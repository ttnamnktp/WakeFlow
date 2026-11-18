"""Stage 3 debug views. Rendering ONLY; never mutate FramePacket.bgr.

Flow vectors and point coordinates are expressed in the resized UNFLIPPED
flow image; mirror is applied to the complete rendered preview at the end.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import cv2
import numpy as np

from core.data_types import FramePacket
from modules.tracking.farneback import FlowObservation
from modules.tracking.motion_signals import MotionOutput


def render_action_preview(packet: FramePacket, *, manager_count: int, scheduled: bool,
                          recognizer=None, mirror_preview: bool = False,
                          flow_enabled: bool = False) -> np.ndarray:
    """Preserve the Stage 2 classification preview, including last_output semantics."""
    display = packet.bgr.copy()
    if mirror_preview:
        display = cv2.flip(display, 1)
    cv2.putText(display,
                f'frame={packet.frame_id}  t={packet.timestamp_s:.3f}s',
                (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    if recognizer is None:
        label = ('TSM off / optical flow active' if flow_enabled
                 else f'TSM scheduled={scheduled}  total={manager_count}')
    elif recognizer.last_output is None or not recognizer.last_output.ready:
        label = f'TSM warming up: {recognizer.processed}/{recognizer.warmup_frames}'
    else:
        last = recognizer.last_output
        label = (f'{last.predicted_class}: '
                 f'Squat={last.probabilities[0]:.2f} '
                 f'Push-up={last.probabilities[1]:.2f}')
    cv2.putText(display, label, (20, 69), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)
    if recognizer is not None:
        cv2.putText(display,
                    f'TSM calls={recognizer.processed}; updated={scheduled}',
                    (20, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (0, 255, 255), 2)
    return display


class FlowDashboard:
    def __init__(self, *, history: int = 240, grid_step: int = 12,
                 arrow_scale: float = 6.0, arrow_threshold: float = 0.25):
        if history < 2 or grid_step < 1 or arrow_scale <= 0 or arrow_threshold < 0:
            raise ValueError('Invalid flow visualization settings')
        self.samples = deque(maxlen=history)
        self.grid_step = grid_step
        self.arrow_scale = arrow_scale
        self.arrow_threshold = arrow_threshold

    @staticmethod
    def _plot(canvas: np.ndarray, values, *, top: int, bottom: int,
              title: str, color: tuple[int, int, int]) -> None:
        left, right = 55, canvas.shape[1] - 12
        cv2.line(canvas, (left, bottom), (right, bottom), (170, 170, 170), 1)
        valid = [(t, v) for t, v in values if v is not None and np.isfinite(v)]
        cv2.putText(canvas, title, (left, top + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.40, (45, 45, 45), 1, cv2.LINE_AA)
        if not valid:
            return
        maxval = max(max(v for _, v in valid) * 1.1, 1.0)
        left_time, right_time = values[0][0], values[-1][0]
        time_span = max(right_time - left_time, 1e-6)
        prev = None
        for t, v in values:
            if v is None or not np.isfinite(v):
                prev = None
                continue
            x = int(left + (right - left) * (t - left_time) / time_span)
            y = int(bottom - (bottom - top - 14) * v / maxval)
            if prev is not None:
                cv2.line(canvas, prev, (x, y), color, 2, cv2.LINE_AA)
            prev = (x, y)
        cv2.putText(canvas, f'{valid[-1][1]:.2f}',
                    (right - 78, top + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, f'max {maxval:.0f}',
                    (4, top + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, (75, 75, 75), 1, cv2.LINE_AA)

    def render(self, packet: FramePacket, obs: FlowObservation,
               motion: MotionOutput, *, mirror_preview: bool = False) -> np.ndarray:
        if packet.frame_id != obs.frame_id or obs.frame_id != motion.frame_id:
            raise ValueError('Cannot render mismatched frame IDs')
        w, h = obs.size_wh
        preview = cv2.resize(packet.bgr, (w, h)).copy()
        if obs.flow_xy is not None:
            for y in range(self.grid_step // 2, h, self.grid_step):
                for x in range(self.grid_step // 2, w, self.grid_step):
                    u, v = obs.flow_xy[y, x]
                    if not np.isfinite(u) or not np.isfinite(v):
                        continue
                    if np.hypot(u, v) < self.arrow_threshold:
                        continue
                    end = (round(x + self.arrow_scale * float(u)),
                           round(y + self.arrow_scale * float(v)))
                    cv2.arrowedLine(preview, (x, y), end, (0, 255, 0),
                                    1, tipLength=0.25)
        for p0, p, valid in zip(obs.origin_xy, obs.current_xy, obs.valid_mask):
            if valid:
                cv2.circle(preview, tuple(np.rint(p0).astype(int)), 2, (0, 0, 255), -1)
                cv2.circle(preview, tuple(np.rint(p).astype(int)), 2, (0, 255, 255), -1)

        if mirror_preview:
            preview = cv2.flip(preview, 1)

        def fmt(v: Optional[float]) -> str:
            return 'N/A' if v is None else f'{v:.1f}'

        # A separate strip leaves flow arrows unobstructed when many points move.
        strip = np.full((45, w, 3), 243, dtype=np.uint8)
        cv2.putText(strip,
                    f'E={fmt(motion.e_px2)} px2 RMS={fmt(motion.rms_px)} px',
                    (7, 15), cv2.FONT_HERSHEY_SIMPLEX, .40, (40, 40, 40), 1)
        cv2.putText(strip,
                    f'epoch={motion.reference_epoch} {motion.status}  tracked={motion.valid_points}/{motion.initial_points}',
                    (7, 32), cv2.FONT_HERSHEY_SIMPLEX, .39, (40, 40, 40), 1)

        # Do not draw a continuous E(t) curve across an automatic/manual
        # reference change: its origin and units are locally re-anchored.
        if motion.reference_changed and self.samples:
            self.samples.append((motion.timestamp_s, None, None))
        self.samples.append((motion.timestamp_s, motion.e_px2,
                             motion.mean_track_magnitude_px_frame))
        graph = np.full((225, w, 3), 246, dtype=np.uint8)
        self._plot(graph, [(t, e) for t, e, _ in self.samples],
                   top=15, bottom=105, title='E(t) [px^2]', color=(235, 100, 15))
        self._plot(graph, [(t, m) for t, _, m in self.samples],
                   top=130, bottom=213, title='Mean track |flow| [px/frame]',
                   color=(25, 120, 205))
        return np.vstack((preview, strip, graph))
