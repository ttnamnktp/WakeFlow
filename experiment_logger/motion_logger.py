"""Stage 3: synchronized per-frame signal/track logs and sparse dense-flow dumps.

No OpenCV processing, training code, model dependency, or GUI dependency.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np

from modules.tracking.farneback import FlowObservation
from modules.tracking.motion_signals import MotionOutput


class MotionCSVLogger:
    HEADERS = [
        'frame_id', 'timestamp_s', 'reference_epoch', 'reference_frame_id',
        'status', 'reference_changed', 'flow_ready', 'delta_time_s',
        'E_px2', 'rms_displacement_px',
        'mean_flow_u_px_frame', 'mean_flow_v_px_frame',
        'mean_track_magnitude_px_frame', 'mean_field_magnitude_px_frame',
        'valid_points', 'initial_points',
    ]
    TRACK_HEADERS = [
        'frame_id', 'timestamp_s', 'reference_epoch', 'point_id',
        'x0', 'y0', 'x', 'y', 'flow_u', 'flow_v',
        'dx_from_reference', 'dy_from_reference', 'valid',
    ]

    def __init__(
        self,
        run_dir: str | Path,
        *,
        log_tracks: bool = True,
        save_fields: bool = True,
        field_save_every: int = 10,
        field_downsample: int = 4,
    ):
        if field_save_every < 1 or field_downsample < 1:
            raise ValueError('field_save_every and field_downsample must be >= 1')
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.save_fields = save_fields
        self.field_save_every = field_save_every
        self.field_downsample = field_downsample
        self.frames_with_flow = 0
        self.rows = 0

        self.summary_fp = (self.run_dir / 'motion_summary.csv').open('w', newline='', encoding='utf-8')
        self.summary_writer = csv.writer(self.summary_fp)
        self.summary_writer.writerow(self.HEADERS)
        self.tracks_fp: Optional[object] = None
        self.tracks_writer: Optional[csv.writer] = None
        if log_tracks:
            self.tracks_fp = (self.run_dir / 'motion_tracks.csv').open('w', newline='', encoding='utf-8')
            self.tracks_writer = csv.writer(self.tracks_fp)
            self.tracks_writer.writerow(self.TRACK_HEADERS)
        self.fields_dir = self.run_dir / 'flow_fields'
        if save_fields:
            self.fields_dir.mkdir(exist_ok=True)

    @staticmethod
    def _fmt(v: Optional[float], digits: int = 6) -> str:
        return '' if v is None else f'{v:.{digits}f}'

    def write(self, obs: FlowObservation, motion: MotionOutput) -> None:
        if obs.frame_id != motion.frame_id or obs.timestamp_s != motion.timestamp_s:
            raise ValueError('Mismatched flow observation and motion signal timestamps')
        self.summary_writer.writerow([
            motion.frame_id, self._fmt(motion.timestamp_s),
            motion.reference_epoch,
            '' if motion.reference_frame_id is None else motion.reference_frame_id,
            motion.status, int(motion.reference_changed), int(motion.flow_ready),
            self._fmt(motion.delta_time_s),
            self._fmt(motion.e_px2), self._fmt(motion.rms_px),
            self._fmt(motion.mean_u_px_frame), self._fmt(motion.mean_v_px_frame),
            self._fmt(motion.mean_track_magnitude_px_frame),
            self._fmt(motion.mean_field_magnitude_px_frame),
            motion.valid_points, motion.initial_points,
        ])
        self.rows += 1

        if self.tracks_writer is not None:
            for j, (p0, p, flow, valid) in enumerate(zip(
                obs.origin_xy, obs.current_xy, obs.sampled_flow_xy, obs.valid_mask
            )):
                disp = p - p0
                self.tracks_writer.writerow([
                    obs.frame_id, self._fmt(obs.timestamp_s), obs.reference_epoch,
                    j, *[self._fmt(float(x)) for x in p0],
                    *[self._fmt(float(x)) for x in p],
                    *[self._fmt(float(x)) for x in flow],
                    *[self._fmt(float(x)) for x in disp], int(valid),
                ])

        if obs.flow_xy is not None:
            self.frames_with_flow += 1
            if self.save_fields and self.frames_with_flow % self.field_save_every == 0:
                # Values remain in pixels of the (320x240) flow image per frame.
                # Only spatial sampling is decimated; vector magnitudes are NOT divided.
                field = obs.flow_xy[::self.field_downsample, ::self.field_downsample]
                np.save(self.fields_dir / f'flow_{obs.frame_id:08d}.npy', field)

        if self.rows % 30 == 0:
            self.summary_fp.flush()
            if self.tracks_fp is not None:
                self.tracks_fp.flush()

    def close(self) -> None:
        for fp in (self.summary_fp, self.tracks_fp):
            if fp is not None and not fp.closed:
                fp.flush()
                fp.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
