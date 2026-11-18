"""Generic output index: every future topic is recorded without editing runner."""
from __future__ import annotations

import csv
from pathlib import Path

from app.consumers.interface import FrameContext


class EventIndexConsumer:
    def __init__(self, *, run_dir: Path):
        self.fp = (run_dir / 'signal_events.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.fp)
        self.writer.writerow(['topic', 'frame_id', 'timestamp_s', 'payload_type'])

    def process(self, context: FrameContext) -> None:
        for event in context.events:
            self.writer.writerow([event.topic, event.frame_id,
                                  f'{event.timestamp_s:.6f}', type(event.payload).__name__])

    def close(self) -> None:
        if not self.fp.closed:
            self.fp.flush()
            self.fp.close()
