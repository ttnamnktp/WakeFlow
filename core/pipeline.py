"""Stage-2 feature dispatch; independent of recognition/tracking/pose algorithms.

Synchronous v1: all plugins operate on the same original FramePacket. Async
plugins with delayed or out-of-order results would need a different ingress.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from core.data_types import FramePacket
from core.feature_store import TemporalFeatureStore
from core.module_interface import FeatureModule
from core.signal_event import SignalEvent


class TimeScheduler:
    """None = every frame; otherwise periodic sampling by frame timestamp."""
    def __init__(self, target_fps: float | None):
        if target_fps is not None and target_fps <= 0:
            raise ValueError('target_fps must be positive or None')
        self.target_fps = target_fps
        self.interval_s = 1 / target_fps if target_fps is not None else None
        self.next_due_s: float | None = None

    def should_run(self, time_s: float) -> bool:
        if self.interval_s is None:
            return True
        if self.next_due_s is None:
            self.next_due_s = time_s
        if time_s + 1e-9 < self.next_due_s:
            return False
        while self.next_due_s <= time_s + 1e-9:
            self.next_due_s += self.interval_s
        return True


@dataclass
class RegisteredModule:
    name: str
    module: FeatureModule
    scheduler: TimeScheduler


class FeaturePipeline:
    def __init__(self, modules: Iterable[RegisteredModule],
                 *, store: TemporalFeatureStore | None = None):
        self.modules = list(modules)
        self.counts = {registered.name: 0 for registered in self.modules}
        if len(self.counts) != len(self.modules):
            raise ValueError('Registered module names must be unique')
        self.store = store if store is not None else TemporalFeatureStore()

    def process_frame(self, packet: FramePacket) -> list[SignalEvent[Any]]:
        emitted: list[SignalEvent[Any]] = []
        for runner in self.modules:
            if not runner.scheduler.should_run(packet.timestamp_s):
                continue
            self.counts[runner.name] += 1
            for event in runner.module.process(packet):
                if not isinstance(event, SignalEvent):
                    raise TypeError(f'{runner.name} must emit SignalEvent, got {type(event)}')
                if (event.frame_id != packet.frame_id or
                        abs(event.timestamp_s - packet.timestamp_s) > 1e-8):
                    raise ValueError(f'{runner.name}: event does not match input frame/time')
                self.store.add(event)
                emitted.append(event)
        return emitted

    def send_command(self, command: str) -> list[str]:
        """Optional module-specific command, e.g. R -> reset tracking reference."""
        handled = []
        for runner in self.modules:
            handler = getattr(runner.module, 'handle_command', None)
            if callable(handler) and handler(command):
                handled.append(runner.name)
        return handled

    def metadata(self) -> dict[str, Any]:
        out = {}
        for runner in self.modules:
            describe = getattr(runner.module, 'metadata', None)
            if callable(describe):
                data = describe()
                if not isinstance(data, dict):
                    raise TypeError('metadata() must return dict')
                for key in data:
                    if key in out:
                        raise ValueError(f'Duplicate metadata key: {key}')
                out.update(data)
        return out
