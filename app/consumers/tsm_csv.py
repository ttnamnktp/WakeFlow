"""TSM-specific CSV *consumer*; feature engine does not import it."""
from __future__ import annotations

from pathlib import Path

from app.consumers.interface import FrameContext
from experiment_logger.signal_logger import TSMCSVLogger


class TSMCSVConsumer:
    def __init__(self, *, run_dir: Path, topic: str = 'action.tsm'):
        self.topic = topic
        self.logger = TSMCSVLogger(run_dir / 'tsm_inference.csv')

    def process(self, context: FrameContext) -> None:
        for event in context.events:
            if event.topic == self.topic:
                self.logger.write(event.payload)

    def close(self) -> None:
        self.logger.close()
