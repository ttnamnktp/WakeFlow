"""Optical flow visualization subscribes to two topics, not a tracker object."""
from __future__ import annotations

from pathlib import Path

import cv2

from app.consumers.interface import FrameContext
from visualization.dashboard import FlowDashboard


class FlowPreviewConsumer:
    def __init__(self, *, run_dir: Path, mirror_preview: bool = False,
                 history: int = 240, grid_step: int = 12,
                 arrow_scale: float = 6.0, arrow_threshold: float = 0.25,
                 observation_topic: str = 'flow.observation',
                 motion_topic: str = 'motion.summary'):
        self.render_config = dict(history=history, grid_step=grid_step,
                                  arrow_scale=arrow_scale,
                                  arrow_threshold=arrow_threshold)
        self.mirror_preview = mirror_preview
        self.observation_topic = observation_topic
        self.motion_topic = motion_topic
        self.dashboard = FlowDashboard(history=history, grid_step=grid_step,
                                       arrow_scale=arrow_scale,
                                       arrow_threshold=arrow_threshold)

    def process(self, context: FrameContext) -> None:
        outputs = {event.topic: event.payload for event in context.events}
        if self.observation_topic not in outputs or self.motion_topic not in outputs:
            return
        rendered = self.dashboard.render(
            context.packet, outputs[self.observation_topic], outputs[self.motion_topic],
            mirror_preview=self.mirror_preview,
        )
        cv2.imshow('Exercise Monitor - Optical Flow', cv2.resize(rendered, (480, 765)))

    def close(self) -> None:
        pass

    def metadata(self) -> dict:
        return {'flow_visualization': dict(self.render_config)}
