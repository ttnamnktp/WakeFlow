"""Tiny Stage-4 consumer demo; adding it only requires a config entry."""
from __future__ import annotations

import json
from pathlib import Path

from app.consumers.interface import FrameContext


class TopicCountConsumer:
    def __init__(self, *, run_dir: Path, output_file: str = 'topic_counts.json'):
        self.path = run_dir / output_file
        self.counts: dict[str, int] = {}

    def process(self, context: FrameContext) -> None:
        for event in context.events:
            self.counts[event.topic] = self.counts.get(event.topic, 0) + 1

    def close(self) -> None:
        self.path.write_text(json.dumps(self.counts, indent=2), encoding='utf-8')
