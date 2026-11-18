"""Shared read-only context for one frame and the events emitted on it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

from core.data_types import FramePacket
from core.feature_store import TemporalFeatureStore
from core.signal_event import SignalEvent


@dataclass(frozen=True)
class FrameContext:
    packet: FramePacket
    events: Sequence[SignalEvent[Any]]
    store: TemporalFeatureStore
    module_calls: Mapping[str, int]


class Consumer(Protocol):
    def process(self, context: FrameContext) -> None:
        ...

    def close(self) -> None:
        ...
