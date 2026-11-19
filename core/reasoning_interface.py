from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence

from core.data_types import FramePacket
from core.feature_store import TemporalFeatureStore
from core.signal_event import SignalEvent


@dataclass(frozen=True)
class ReasoningContext:
    packet: FramePacket
    feature_events: Sequence[SignalEvent[Any]]
    store: TemporalFeatureStore


class ReasoningModule(Protocol):

    def process(
        self,
        context: ReasoningContext
    ) -> Iterable[SignalEvent[Any]]:
        ...