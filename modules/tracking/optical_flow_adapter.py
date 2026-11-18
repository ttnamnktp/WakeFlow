"""FramePacket -> [FlowObservation event, MotionOutput event].

Reuses FarnebackTracker and MotionSignalExtractor unmodified.
A reference reset is a tracking epoch change, never a detected exercise rep.
"""
from __future__ import annotations

from core.data_types import FramePacket
from core.signal_event import SignalEvent
from modules.tracking.farneback import FarnebackTracker
from modules.tracking.motion_signals import MotionSignalExtractor


class OpticalFlowAdapter:
    def __init__(self, *, size_wh, max_points, quality_level, min_distance,
                 block_size, min_points, min_valid_fraction, auto_reinitialize,
                 farneback):
        params = dict(
            size_wh=tuple(size_wh),
            max_points=int(max_points),
            quality_level=float(quality_level),
            min_distance=float(min_distance),
            block_size=int(block_size),
            min_points=int(min_points),
            min_valid_fraction=float(min_valid_fraction),
            auto_reinitialize=bool(auto_reinitialize),
            **farneback,
        )
        self.tracker = FarnebackTracker(**params)
        self.extractor = MotionSignalExtractor()
        self.config = dict(
            size_wh=list(size_wh), max_points=max_points, quality_level=quality_level,
            min_distance=min_distance, block_size=block_size, min_points=min_points,
            min_valid_fraction=min_valid_fraction, auto_reinitialize=auto_reinitialize,
            farneback=dict(farneback),
        )

    def process(self, frame: FramePacket):
        obs = self.tracker.process(frame)
        motion = self.extractor.process(obs)
        return [
            SignalEvent('flow.observation', frame.frame_id, frame.timestamp_s, obs),
            SignalEvent('motion.summary', frame.frame_id, frame.timestamp_s, motion),
        ]

    def handle_command(self, command: str) -> bool:
        if command == 'reset_reference':
            self.tracker.reset_reference()
            return True
        return False

    def metadata(self):
        cfg = dict(self.config)
        cfg['coordinate_system'] = '320x240 unflipped frame; x right, y down'
        cfg['field_unit'] = 'pixel displacement per processed frame'
        cfg['reference_semantics'] = (
            'full-frame auto-corners; first available frame; '
            'optionally reinitialize on loss'
        )
        return {'tracking': cfg}
