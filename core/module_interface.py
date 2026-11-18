"""Minimal structural interface for synchronous frame-to-feature plugins.

A plugin may return zero, one, or many events per scheduled frame.
Optional metadata()/handle_command() methods are discovered dynamically.
"""
from __future__ import annotations

from typing import Any, Iterable, Protocol

from core.data_types import FramePacket
from core.signal_event import SignalEvent


class FeatureModule(Protocol):
    def process(self, frame: FramePacket) -> Iterable[SignalEvent[Any]]:
        ...
