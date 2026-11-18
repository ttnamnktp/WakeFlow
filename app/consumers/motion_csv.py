"""Pair same-frame dense flow + scalar signals for the original CSV logger."""
from __future__ import annotations

from pathlib import Path

from app.consumers.interface import FrameContext
from experiment_logger.motion_logger import MotionCSVLogger


class MotionCSVConsumer:
    def __init__(self, *, run_dir: Path, log_tracks: bool = True,
                 save_fields: bool = True, field_save_every: int = 10,
                 field_downsample: int = 4,
                 observation_topic: str = 'flow.observation',
                 motion_topic: str = 'motion.summary'):
        self.log_config = dict(log_tracks=log_tracks, save_fields=save_fields,
                               field_save_every=field_save_every,
                               field_downsample=field_downsample)
        self.observation_topic = observation_topic
        self.motion_topic = motion_topic
        self.logger = MotionCSVLogger(
            run_dir, log_tracks=log_tracks, save_fields=save_fields,
            field_save_every=field_save_every,
            field_downsample=field_downsample,
        )

    def process(self, context: FrameContext) -> None:
        outputs = {event.topic: event.payload for event in context.events}
        if self.observation_topic in outputs and self.motion_topic in outputs:
            self.logger.write(outputs[self.observation_topic], outputs[self.motion_topic])

    def close(self) -> None:
        self.logger.close()

    def metadata(self) -> dict:
        return {'flow_logging': dict(self.log_config)}
