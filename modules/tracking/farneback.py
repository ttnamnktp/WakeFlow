"""Stage 3: frame-to-frame Farnebäck flow and flow-guided corner trajectories.

No webcam, no classification, no repetition counting, and no manual ROI.
Coordinates are always in the RESIZED, UNFLIPPED flow image, in pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from core.data_types import FramePacket


@dataclass(frozen=True)
class FlowObservation:
    """Intermediate, inspectable tracking result for ONE FramePacket.

    flow_xy[y,x] = (dx,dy), measured in pixels per adjacent processed frame.
    origin_xy/current_xy/sample_flow_xy each have shape (N, 2).
    valid_mask has shape (N,). Arrays must be treated as read-only by callers.
    """
    frame_id: int
    timestamp_s: float
    size_wh: tuple[int, int]
    flow_xy: Optional[np.ndarray]
    origin_xy: np.ndarray
    current_xy: np.ndarray
    valid_mask: np.ndarray
    sampled_flow_xy: np.ndarray
    reference_epoch: int
    reference_frame_id: Optional[int]
    status: str
    reference_changed: bool
    delta_time_s: Optional[float]


class FarnebackTracker:
    """Dense flow + sparse point trajectories sampled from that dense flow.

    Features are initialized over the entire frame; they are NOT person joints.
    The reference is a *tracking epoch*, not the start of an exercise rep.
    When too few tracks remain, a fresh epoch is made and explicitly logged.
    """

    def __init__(
        self,
        *,
        size_wh: tuple[int, int] = (320, 240),
        max_points: int = 100,
        quality_level: float = 0.01,
        min_distance: float = 6,
        block_size: int = 5,
        min_points: int = 10,
        min_valid_fraction: float = 0.20,
        auto_reinitialize: bool = True,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        flags: int = 0,
    ):
        w, h = size_wh
        if w <= 0 or h <= 0:
            raise ValueError('size_wh must have positive width and height')
        if max_points < 1 or min_points < 1 or min_points > max_points:
            raise ValueError('Require 1 <= min_points <= max_points')
        if not (0 < quality_level <= 1):
            raise ValueError('quality_level must be in (0, 1]')
        if not (0 < min_valid_fraction <= 1):
            raise ValueError('min_valid_fraction must be in (0, 1]')
        if min_distance < 0 or block_size < 3 or block_size % 2 == 0:
            raise ValueError('invalid corner-detection settings')
        if not (0 < pyr_scale < 1) or levels < 1 or winsize < 1 or iterations < 1:
            raise ValueError('invalid Farneback settings')
        if poly_n not in (5, 7) or poly_sigma <= 0:
            raise ValueError('poly_n must be 5 or 7 and poly_sigma must be positive')

        self.size_wh = (int(w), int(h))
        self.max_points = int(max_points)
        self.quality_level = float(quality_level)
        self.min_distance = float(min_distance)
        self.block_size = int(block_size)
        self.min_points = int(min_points)
        self.min_valid_fraction = float(min_valid_fraction)
        self.auto_reinitialize = bool(auto_reinitialize)
        self.farneback_args = (
            float(pyr_scale), int(levels), int(winsize), int(iterations),
            int(poly_n), float(poly_sigma), int(flags),
        )

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_timestamp_s: Optional[float] = None
        self.origin_xy: Optional[np.ndarray] = None
        self.current_xy: Optional[np.ndarray] = None
        self.valid_mask: Optional[np.ndarray] = None
        self.reference_epoch = 0
        self.reference_frame_id: Optional[int] = None
        self.last_frame_id: Optional[int] = None
        self._manual_reset_pending = False

    def reset_reference(self) -> None:
        """Re-anchor on NEXT frame. Preserve prev_gray for continuous optical flow."""
        self.origin_xy = self.current_xy = self.valid_mask = None
        self.reference_frame_id = None
        self._manual_reset_pending = True

    def reset_stream(self) -> None:
        """Reset everything when switching to a genuinely new video stream."""
        self.prev_gray = None
        self.prev_timestamp_s = None
        self.last_frame_id = None
        self.origin_xy = self.current_xy = self.valid_mask = None
        self.reference_epoch = 0
        self.reference_frame_id = None
        self._manual_reset_pending = False

    def _init_reference(self, gray: np.ndarray, frame_id: int) -> bool:
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_points,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=self.block_size,
        )
        if corners is None or len(corners) < self.min_points:
            self.origin_xy = self.current_xy = self.valid_mask = None
            self.reference_frame_id = None
            return False
        self.origin_xy = corners.reshape(-1, 2).astype(np.float32)
        self.current_xy = self.origin_xy.copy()
        self.valid_mask = np.ones(len(self.origin_xy), dtype=bool)
        self.reference_epoch += 1
        self.reference_frame_id = frame_id
        return True

    def process(self, packet: FramePacket) -> FlowObservation:
        if self.last_frame_id is not None and packet.frame_id <= self.last_frame_id:
            raise ValueError('Frame IDs must be strictly increasing within one stream')
        if self.prev_timestamp_s is not None and packet.timestamp_s < self.prev_timestamp_s:
            raise ValueError('Timestamps must be nondecreasing within one stream')
        self.last_frame_id = packet.frame_id

        small = cv2.resize(packet.bgr, self.size_wh, interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        dt = None if self.prev_timestamp_s is None else packet.timestamp_s - self.prev_timestamp_s
        if dt is not None and dt <= 0:
            dt = None  # Video timestamps can repeat due to source/container rounding.
        flow = None
        if self.prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None, *self.farneback_args
            )
        self.prev_gray = gray
        self.prev_timestamp_s = packet.timestamp_s

        changed = False
        status = 'tracking'
        if self.origin_xy is None:
            changed = self._init_reference(gray, packet.frame_id)
            status = ('manual_reference_reset' if self._manual_reset_pending
                      else 'reference_initialized') if changed else 'no_features'
            if changed:
                self._manual_reset_pending = False
        elif flow is not None:
            # Flow vectors are defined at PREVIOUS frame locations. Sample along
            # the trajectory, NOT repeatedly at the original reference points.
            sample_x = np.clip(self.current_xy[:, 0], 0, self.size_wh[0] - 1)
            sample_y = np.clip(self.current_xy[:, 1], 0, self.size_wh[1] - 1)
            remap_x = sample_x.reshape(1, -1).astype(np.float32)
            remap_y = sample_y.reshape(1, -1).astype(np.float32)
            sampled = cv2.remap(flow, remap_x, remap_y, cv2.INTER_LINEAR).reshape(-1, 2)
            sampled = sampled.astype(np.float32)
            finite = np.isfinite(sampled).all(axis=1)
            proposed = self.current_xy + sampled
            in_bounds = (
                (proposed[:, 0] >= 0) & (proposed[:, 0] < self.size_wh[0]) &
                (proposed[:, 1] >= 0) & (proposed[:, 1] < self.size_wh[1])
            )
            self.valid_mask &= finite & in_bounds
            self.current_xy[self.valid_mask] = proposed[self.valid_mask]

            min_remaining = max(self.min_points, int(np.ceil(len(self.origin_xy) * self.min_valid_fraction)))
            if np.count_nonzero(self.valid_mask) < min_remaining:
                if self.auto_reinitialize:
                    changed = self._init_reference(gray, packet.frame_id)
                    status = 'reference_reinitialized' if changed else 'no_features'
                else:
                    status = 'tracks_depleted'

        if self.origin_xy is None:
            origin = current = sampled_output = np.empty((0, 2), dtype=np.float32)
            valid = np.empty((0,), dtype=bool)
        else:
            origin = self.origin_xy.copy()
            current = self.current_xy.copy()
            valid = self.valid_mask.copy()
            if flow is None or changed:
                sampled_output = np.zeros_like(current)
            else:
                # Recover the displacement *for this frame* for only valid tracks.
                # Note invalid tracks have undefined motion and are zeroed out.
                sampled_output = sampled.copy()
                sampled_output[~valid] = 0.0

        return FlowObservation(
            frame_id=packet.frame_id,
            timestamp_s=packet.timestamp_s,
            size_wh=self.size_wh,
            flow_xy=flow,
            origin_xy=origin,
            current_xy=current,
            valid_mask=valid,
            sampled_flow_xy=sampled_output,
            reference_epoch=self.reference_epoch,
            reference_frame_id=self.reference_frame_id,
            status=status,
            reference_changed=changed,
            delta_time_s=dt,
        )
