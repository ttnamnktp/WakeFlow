"""Shared envelope for one result emitted by a Stage-2 feature module.

The payload intentionally keeps its OWN type (ActionOutput, MotionOutput, etc.).
This envelope is a transport contract, not a feature schema.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Generic, TypeVar

T = TypeVar('T')


@dataclass(frozen=True)
class SignalEvent(Generic[T]):
    topic: str
    frame_id: int
    timestamp_s: float
    payload: T

    def __post_init__(self):
        if not self.topic or not self.topic.strip():
            raise ValueError('SignalEvent.topic must be nonempty')
        if self.frame_id < 0 or not isfinite(self.timestamp_s) or self.timestamp_s < 0:
            raise ValueError('Invalid SignalEvent frame/time metadata')
