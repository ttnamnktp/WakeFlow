"""Pure transformation: FlowObservation -> per-frame scalar motion signals.

No model, camera, tracking state, visualization, or repetition-counting logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from modules.tracking.farneback import FlowObservation


@dataclass(frozen=True)
class MotionOutput:
    frame_id: int
    timestamp_s: float
    reference_epoch: int
    reference_frame_id: Optional[int]
    status: str
    reference_changed: bool
    flow_ready: bool
    delta_time_s: Optional[float]
    e_px2: Optional[float]
    rms_px: Optional[float]
    mean_u_px_frame: Optional[float]
    mean_v_px_frame: Optional[float]
    mean_track_magnitude_px_frame: Optional[float]
    mean_field_magnitude_px_frame: Optional[float]
    valid_points: int
    initial_points: int


class MotionSignalExtractor:
    """Stateless: easy to unit test and replace without changing tracking."""

    def process(self, obs: FlowObservation) -> MotionOutput:
        valid_count = int(np.count_nonzero(obs.valid_mask))
        initial_count = len(obs.origin_xy)
        e = rms = mu = mv = mean_track_mag = mean_field_mag = None

        if valid_count:
            displacement = obs.current_xy[obs.valid_mask] - obs.origin_xy[obs.valid_mask]
            e = float(np.mean(np.sum(displacement ** 2, axis=1)))
            rms = float(np.sqrt(e))

        if obs.flow_xy is not None:
            finite_field = np.isfinite(obs.flow_xy).all(axis=2)
            if np.any(finite_field):
                mean_field_mag = float(np.linalg.norm(obs.flow_xy[finite_field], axis=1).mean())
            if valid_count and not obs.reference_changed:
                # Track-wise flow is undefined at a freshly re-anchored epoch;
                # keep it missing rather than logging a misleading zero.
                sampled = obs.sampled_flow_xy[obs.valid_mask]
                mu, mv = (float(v) for v in sampled.mean(axis=0))
                mean_track_mag = float(np.linalg.norm(sampled, axis=1).mean())

        return MotionOutput(
            frame_id=obs.frame_id,
            timestamp_s=obs.timestamp_s,
            reference_epoch=obs.reference_epoch,
            reference_frame_id=obs.reference_frame_id,
            status=obs.status,
            reference_changed=obs.reference_changed,
            flow_ready=obs.flow_xy is not None,
            delta_time_s=obs.delta_time_s,
            e_px2=e,
            rms_px=rms,
            mean_u_px_frame=mu,
            mean_v_px_frame=mv,
            mean_track_magnitude_px_frame=mean_track_mag,
            mean_field_magnitude_px_frame=mean_field_mag,
            valid_points=valid_count,
            initial_points=initial_count,
        )
