"""Preview from SignalEvent/store, never from the TSM recognizer object."""
from __future__ import annotations

from pathlib import Path

import cv2

from app.consumers.interface import FrameContext


class MainPreviewConsumer:
    def __init__(self, *, run_dir: Path, mirror_preview: bool = False,
                 warmup_frames: int = 16, classes=('Squat', 'Push-up'),
                 action_topic: str = 'action.tsm', action_module: str = 'tsm'):
        self.mirror_preview = mirror_preview
        self.warmup_frames = int(warmup_frames)
        self.classes = tuple(classes)
        self.action_topic = action_topic
        self.action_module = action_module

    def process(self, context: FrameContext) -> None:
        packet = context.packet
        display = packet.bgr.copy()
        if self.mirror_preview:
            display = cv2.flip(display, 1)
        cv2.putText(display, f'frame={packet.frame_id}  t={packet.timestamp_s:.3f}s',
                    (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
        count = context.module_calls.get(self.action_module)
        updated = any(e.topic == self.action_topic for e in context.events)
        latest = context.store.latest(self.action_topic)
        if count is None:
            label = 'TSM off'
        elif latest is None or not latest.payload.ready or latest.payload.probabilities is None:
            label = f'TSM warming up: {count}/{self.warmup_frames}'
        else:
            out = latest.payload
            probs = out.probabilities
            formatted = ' '.join(f'{name}={prob:.2f}' for name, prob in zip(self.classes, probs))
            label = f'{out.predicted_class}: {formatted}'
        cv2.putText(display, label, (20, 69), cv2.FONT_HERSHEY_SIMPLEX,
                    .6, (0, 255, 0), 2)
        if count is not None:
            cv2.putText(display, f'TSM calls={count}; updated={updated}',
                        (20, 103), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 255, 255), 2)
        topics = ', '.join(context.store.topics())
        cv2.putText(display, f'Topics: {topics[:90]}',
                    (15, display.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    .38, (255, 255, 0), 1)
        cv2.imshow('Exercise Monitor - Main', display)

    def close(self) -> None:
        pass
