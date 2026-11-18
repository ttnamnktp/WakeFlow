"""Bounded, topic-keyed time histories for Stage-3 consumers.

All access is in the synchronous processing thread. Events must arrive in
nondecreasing timestamp order *within each topic*. This does not resample or
forward-fill TSM outputs. Topics with large dense arrays should have tiny
buffers, or be excluded from long-lived storage entirely.
"""
from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Deque, Mapping

from core.signal_event import SignalEvent


class TemporalFeatureStore:
    def __init__(self, max_events_per_topic: int = 240,
                 max_events_by_topic: Mapping[str, int] | None = None):
        if max_events_per_topic < 1:
            raise ValueError('max_events_per_topic must be >= 1')
        self.default_limit = int(max_events_per_topic)
        self.topic_limits = dict(max_events_by_topic or {})
        if any(limit < 1 for limit in self.topic_limits.values()):
            raise ValueError('Topic history limits must be >= 1')
        self._events: dict[str, Deque[SignalEvent[Any]]] = {}

    def add(self, event: SignalEvent[Any]) -> None:
        if not isinstance(event, SignalEvent):
            raise TypeError('Store only accepts SignalEvent')
        if event.topic not in self._events:
            limit = self.topic_limits.get(event.topic, self.default_limit)
            self._events[event.topic] = deque(maxlen=limit)
        history = self._events[event.topic]
        if history and event.timestamp_s < history[-1].timestamp_s:
            raise ValueError(f'Out-of-order event for topic {event.topic!r}')
        history.append(event)

    def topics(self) -> list[str]:
        return sorted(self._events)

    def window(self, topic: str, start_s: float, end_s: float) -> list[SignalEvent[Any]]:
        if start_s > end_s:
            raise ValueError('start_s cannot exceed end_s')
        return [event for event in self._events.get(topic, ())
                if start_s <= event.timestamp_s <= end_s]

    def latest(self, topic: str, *, now_s: float | None = None,
               max_age_s: float | None = None) -> SignalEvent[Any] | None:
        if max_age_s is not None and (max_age_s < 0 or now_s is None):
            raise ValueError('max_age_s requires now_s and must be nonnegative')
        history = self._events.get(topic)
        if not history:
            return None
        event = history[-1]
        if max_age_s is not None and (
                now_s < event.timestamp_s or now_s - event.timestamp_s > max_age_s):
            return None
        return event
