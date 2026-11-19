"""Test Stage 2 -> Stage 3 -> Stage 4 event transport and darkness semantics."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from core.data_types import FramePacket
from core.feature_store import TemporalFeatureStore
from core.pipeline import FeaturePipeline
from core.module_registry import configured_modules
from reasoning.darkness_counter.darkness_counter import DarknessCounter
from core.reasoning_interface import ReasoningContext
from core.reasoning_pipeline import ReasoningPipeline
from core.reasoning_registry import configured_reasoners
from app.consumers.interface import FrameContext
from app.consumers.main_preview import MainPreviewConsumer

ROOT = Path(__file__).resolve().parents[1]


def frame(frame_id, time_s, brightness):
    return FramePacket(frame_id, time_s, np.full((40, 50, 3), brightness, np.uint8))


class ReasoningDemoTests(unittest.TestCase):
    def test_pixel_mean_and_darkness_count_once_per_episode(self):
        cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
        for spec in cfg['feature_pipeline']['modules']:
            spec['enabled'] = spec['name'] == 'pixel_mean'
        store = TemporalFeatureStore()
        feature_pipeline = FeaturePipeline(configured_modules(cfg), store=store)
        reasoning = ReasoningPipeline(configured_reasoners(cfg), store)
        times_values = [
            (0., 5), (1., 5), (2.99, 5), (3., 5), (4., 5),
            (5., 150), (6., 5), (8.9, 5), (9., 5),
        ]
        expected_counts = [0, 0, 0, 1, 1, 1, 1, 1, 2]
        triggers = []
        for index, (time_s, brightness) in enumerate(times_values):
            packet = frame(index, time_s, brightness)
            events = feature_pipeline.process_frame(packet)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].payload.mean_value, brightness)
            decisions = reasoning.process_frame(packet, events)
            self.assertEqual(len(decisions), 1)
            self.assertEqual(decisions[0].topic, 'decision.darkness')
            self.assertEqual(decisions[0].payload.dark_count, expected_counts[index])
            triggers.append(decisions[0].payload.count_incremented)
        self.assertEqual([i for i, triggered in enumerate(triggers) if triggered], [3, 8])
        self.assertEqual(store.topics(), ['decision.darkness', 'image.pixel_mean'])
        self.assertEqual(len(store.window('decision.darkness', 0, 10)), 9)

    def test_reasoning_ignores_missing_pixel_event(self):
        store = TemporalFeatureStore()
        reasoner = DarknessCounter()
        packet = frame(0, 0, 0)
        self.assertEqual(reasoner.process(ReasoningContext(packet, (), store)), [])

    def test_main_preview_generic_fields(self):
        cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
        main_cfg = next(x for x in cfg['consumers'] if x['name'] == 'main_preview')
        with TemporaryDirectory() as td:
            preview = MainPreviewConsumer(run_dir=Path(td),
                                          extra_fields=main_cfg['params']['extra_fields'])
            packet = FramePacket(0, 3.1, np.full((240, 320, 3), 10, np.uint8))
            store = TemporalFeatureStore()
            events = []
            from core.signal_event import SignalEvent
            from modules.image_stats.pixel_mean import PixelMeanOutput
            from reasoning.darkness_counter.darkness_counter import DarknessOutput
            events.append(SignalEvent('image.pixel_mean', 0, 3.1, PixelMeanOutput(10.0)))
            events.append(SignalEvent('decision.darkness', 0, 3.1,
                                      DarknessOutput(1, True, 3.1, True)))
            for event in events:
                store.add(event)
            labels = []
            def intercept_puttext(image, text, *args, **kwargs):
                labels.append(text)
                return image
            with patch('app.consumers.main_preview.cv2.putText', side_effect=intercept_puttext), \
                 patch('app.consumers.main_preview.cv2.imshow'):
                preview.process(FrameContext(packet, events, store, {'pixel_mean': 1}))
            self.assertIn('Pixel mean: 10.0', labels)
            self.assertIn('Dark count: 1', labels)
            self.assertIn('Dark duration (s): 3.1', labels)


if __name__ == '__main__':
    unittest.main()
