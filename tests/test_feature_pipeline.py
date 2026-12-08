"""New pipeline regression: real Flow, mocked checkpoint-free TSM, plug-in demo."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest import mock

import cv2
import numpy as np
import yaml

from core.data_types import FramePacket
from core.feature_store import TemporalFeatureStore
from core.module_registry import configured_modules
from core.pipeline import FeaturePipeline, TimeScheduler
from core.signal_event import SignalEvent
from modules.tracking.farneback import FarnebackTracker
from modules.tracking.motion_signals import MotionSignalExtractor


ROOT = Path(__file__).resolve().parents[1]


class FeatureStreamTests(unittest.TestCase):
    def test_8fps_scheduler_matches_original_frame_manager(self):
        scheduler = TimeScheduler(8)
        selected = [i for i in range(30) if scheduler.should_run(i / 30)]
        self.assertEqual(selected, [0, 4, 8, 12, 15, 19, 23, 27])

    def test_store_topic_history_bounded_and_not_forward_filled(self):
        store = TemporalFeatureStore(max_events_per_topic=2,
                                     max_events_by_topic={'flow.observation': 1})
        for i in range(4):
            store.add(SignalEvent('motion.summary', i, i / 10, {'E': i}))
            store.add(SignalEvent('flow.observation', i, i / 10, 'field'))
        self.assertEqual([e.frame_id for e in store.window('motion.summary', 0, 1)],
                         [2, 3])
        self.assertEqual(len(store.window('flow.observation', 0, 1)), 1)
        self.assertIsNone(store.latest('action.tsm'))
        self.assertIsNone(store.latest('motion.summary', now_s=2, max_age_s=.2))
        with self.assertRaises(ValueError):
            store.add(SignalEvent('motion.summary', 0, 0.0, None))

   
    def test_pose_plugin_enabled_only_via_config(self):
        config = yaml.safe_load((ROOT / "config.yaml").read_text())

        # Isolate PoseMock from all other feature modules.
        config["feature_pipeline"]["modules"] = [
            {
                "name": "pose_mock",
                "class": "examples.pose_mock:PoseMock",
                "target_fps": 15,
                "enabled": True,
            }
        ]

        registered = configured_modules(config)
        pipeline = FeaturePipeline(registered)

        for i in range(12):
            frame = FramePacket(
                i, i / 30,
                np.zeros((20, 20, 3), np.uint8)
            )
            pipeline.process_frame(frame)

        self.assertEqual(pipeline.counts, {"pose_mock": 6})
        self.assertEqual(pipeline.store.topics(), ["pose.mock"])
        self.assertEqual(
            pipeline.store.latest("pose.mock").frame_id, 10
        )


    def test_real_flow_adapter_keeps_original_signals(self):
        config = yaml.safe_load((ROOT / 'config.yaml').read_text())
        registered = configured_modules(config, selected={'optical_flow'})
        pipeline = FeaturePipeline(registered)
        rng = np.random.default_rng(123)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8),
                                (5, 5), 0)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        frame0 = FramePacket(0, 0.0, img)
        moved = cv2.warpAffine(gray, np.float32([[1, 0, 2], [0, 1, 1]]),
                                 (320, 240), borderMode=cv2.BORDER_REFLECT)
        frame1 = FramePacket(1, 1/30, cv2.cvtColor(moved, cv2.COLOR_GRAY2BGR))
        p0 = pipeline.process_frame(frame0)
        p1 = pipeline.process_frame(frame1)
        self.assertEqual([ev.topic for ev in p0], ['flow.observation', 'motion.summary'])
        self.assertEqual([ev.topic for ev in p1], ['flow.observation', 'motion.summary'])
        self.assertFalse(p0[1].payload.flow_ready)
        self.assertTrue(p1[1].payload.flow_ready)
        self.assertGreater(p1[1].payload.mean_field_magnitude_px_frame, 0)
        np.testing.assert_array_equal(frame0.bgr, img)
        self.assertEqual(len(pipeline.store.window('flow.observation', 0, 100)), 2)
        self.assertEqual(pipeline.send_command('reset_reference'), ['optical_flow'])
        p2 = pipeline.process_frame(FramePacket(2, 2/30, frame1.bgr))
        self.assertEqual(p2[1].payload.status, 'manual_reference_reset')

    def test_consumer_plugin_is_loaded_from_config_without_runner_changes(self):
        from app.consumers.interface import FrameContext
        from app.consumers.registry import configured_consumers
        with TemporaryDirectory() as td:
            run_dir = Path(td)
            cfg = {'consumers': [
                {'name': 'counter', 'class': 'examples.topic_counter:TopicCountConsumer',
                 'enabled': True},
                {'name': 'optional_flow', 'class': 'app.consumers.motion_csv:MotionCSVConsumer',
                 'requires_modules': ['optical_flow'], 'enabled': True},
            ]}
            consumers = configured_consumers(cfg, run_dir=run_dir,
                                             enabled_modules={'pose_mock'}, no_display=True)
            self.assertEqual([name for name, _ in consumers], ['counter'])
            store = TemporalFeatureStore()
            packet = FramePacket(0, 0., np.zeros((8, 8, 3), np.uint8))
            event = SignalEvent('pose.mock', 0, 0., {'knee': 100})
            store.add(event)
            for _, consumer in consumers:
                consumer.process(FrameContext(packet, [event], store, {'pose_mock': 1}))
                consumer.close()
            self.assertEqual(json.loads((run_dir / 'topic_counts.json').read_text()),
                             {'pose.mock': 1})

    def test_main_pipeline_logs_original_topics_and_pose_without_code_changes(self):
        import main as application
        import modules.recognition.online_tsm as recognition
        from modules.recognition.online_tsm import ActionOutput

        with TemporaryDirectory() as td:
            tmp = Path(td)
            video = tmp / 'moving.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'),
                                     30.0, (320, 240))
            if not writer.isOpened():
                self.skipTest('MJPG video writer is not available')
            rng = np.random.default_rng(321)
            gray = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8),
                                    (5, 5), 0)
            for i in range(12):
                translated = cv2.warpAffine(gray,
                        np.float32([[1, 0, i], [0, 1, 0]]), (320, 240),
                        borderMode=cv2.BORDER_REFLECT)
                writer.write(cv2.cvtColor(translated, cv2.COLOR_GRAY2BGR))
            writer.release()

            cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
            cfg['logging']['run_root'] = str(tmp / 'runs')
            # This older test explicitly exercises the original two feature
            # modules + pose; disable the new demo plugin in this fixture.
            cfg['feature_pipeline']['modules'] = [m for m in cfg['feature_pipeline']['modules']
                                                   if m['name'] != 'pixel_mean']
            cfg['feature_pipeline']['modules'].append({
                'name': 'pose_mock',
                'class': 'examples.pose_mock:PoseMock',
                'enabled': True, 'target_fps': 15,
            })
            cfg_path = tmp / 'with_pose.yaml'
            cfg_path.write_text(yaml.safe_dump(cfg))
            ckpt = tmp / 'fake.pt'
            ckpt.write_bytes(b'fake checkpoint; torch is mocked')

            class FakeRecognizer:
                def __init__(self, *, checkpoint, classes,
                             warmup_frames, logit_avg_window, **kwargs):
                    self.checkpoint_path = Path(checkpoint)
                    self.model_dir = tmp
                    self.device = 'cpu'
                    self.classes = tuple(classes)
                    self.warmup_frames = warmup_frames
                    self.logit_avg_window = logit_avg_window
                    self.processed = 0
                    self.last_output = None
                def process(self, frame):
                    self.processed += 1
                    out = ActionOutput(
                        frame_id=frame.frame_id, timestamp_s=frame.timestamp_s,
                        inference_index=self.processed, ready=True,
                        raw_logits=(1.,0.), raw_probabilities=(.7,.3),
                        averaged_logits=(1.,0.), probabilities=(.7,.3),
                        predicted_class='Squat', inference_ms=0.1,
                    )
                    self.last_output = out
                    return out

            argv = [
                'main.py', '--config', str(cfg_path), 
                '--source', str(video), '--checkpoint', str(ckpt),
                '--no-display', '--max-frames', '12',
            ]
            with mock.patch.object(sys, 'argv', argv), \
                 mock.patch.object(recognition, 'OnlineTSMRecognizer', FakeRecognizer):
                application.main()
            run_dir, = (tmp / 'runs').glob('run_*')
            with (run_dir / 'signal_events.csv').open(newline='') as f:
                events = list(csv.DictReader(f))
            counts = {name: sum(row['topic'] == name for row in events)
                      for name in ['action.tsm','flow.observation',
                                   'motion.summary', 'pose.mock']}
            self.assertEqual(counts, {'action.tsm': 3, 'flow.observation': 12,
                                      'motion.summary': 12, 'pose.mock': 6})
            with (run_dir / 'tsm_inference.csv').open(newline='') as f:
                actions = list(csv.DictReader(f))
            with (run_dir / 'motion_summary.csv').open(newline='') as f:
                motions = list(csv.DictReader(f))
            self.assertEqual([int(row['frame_id']) for row in actions], [0,4,8])
            self.assertEqual([int(row['frame_id']) for row in motions], list(range(12)))
            meta = json.loads((run_dir / 'run_metadata.json').read_text())
            self.assertEqual(meta['module_calls'],
                             {'tsm': 3, 'optical_flow': 12, 'pose_mock': 6})
            self.assertIn('checkpoint_sha256', meta['recognition'])
            self.assertIn('tracking', meta)


if __name__ == '__main__':
    unittest.main()
