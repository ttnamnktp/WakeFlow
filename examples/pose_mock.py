"""Example extension plugin (SYNTHETIC, NOT MediaPipe).

Replace with an actual model later without editing FeaturePipeline/main.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import pi, sin

from core.data_types import FramePacket
from core.signal_event import SignalEvent


@dataclass(frozen=True)
class PoseMockOutput:
    knee_angle_deg: float
    confidence: float


class PoseMock:
    def process(self, frame: FramePacket):
        out = PoseMockOutput(
            knee_angle_deg=120 + 35 * sin(2 * pi * frame.timestamp_s),
            confidence=0.98,
        )
        return [SignalEvent('pose.mock', frame.frame_id, frame.timestamp_s, out)]
