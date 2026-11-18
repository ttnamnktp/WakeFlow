"""Offline regression checks for new optical-flow module (no webcam/TSM weights)."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from core.data_types import FramePacket
from experiment_logger.motion_logger import MotionCSVLogger
from modules.tracking.farneback import FarnebackTracker
from modules.tracking.motion_signals import MotionSignalExtractor
from visualization.dashboard import FlowDashboard


class FlowTests(unittest.TestCase):
    @staticmethod
    def frame_sequence(n=6):
        rng = np.random.default_rng(2026)
        gray = rng.integers(0, 256, (240, 320), dtype=np.uint8)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        out = []
        for i in range(n):
            warped = cv2.warpAffine(
                gray, np.float32([[1, 0, i * 2], [0, 1, i]]),
                (320, 240), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            out.append(FramePacket(i, i / 30, cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)))
        return out

    def test_translation_flow_and_e_match_known_2d_motion(self):
        tracker = FarnebackTracker()
        signals = MotionSignalExtractor()
        packets = self.frame_sequence()
        original = packets[1].bgr.copy()
        result = []
        for p in packets:
            obs = tracker.process(p)
            result.append((obs, signals.process(obs)))
        first = result[0][1]
        self.assertEqual(first.reference_epoch, 1)
        self.assertEqual(first.reference_frame_id, 0)
        self.assertFalse(first.flow_ready)
        self.assertEqual(first.e_px2, 0)
        self.assertEqual(first.initial_points, 100)
        last = result[-1][1]
        self.assertTrue(last.flow_ready)
        self.assertGreater(last.valid_points, 80)
        self.assertEqual(last.reference_epoch, 1)
        self.assertAlmostEqual(last.mean_u_px_frame, 2, delta=.2)
        self.assertAlmostEqual(last.mean_v_px_frame, 1, delta=.2)
        self.assertAlmostEqual(last.e_px2, 125, delta=15)
        self.assertAlmostEqual(last.rms_px, np.sqrt(125), delta=1)
        np.testing.assert_array_equal(packets[1].bgr, original)

    def test_featureless_stream_returns_missing_signal_not_fake_zero(self):
        tracker = FarnebackTracker()
        extractor = MotionSignalExtractor()
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        a = extractor.process(tracker.process(FramePacket(0, 0.0, blank)))
        b = extractor.process(tracker.process(FramePacket(1, 0.033, blank)))
        self.assertEqual(a.status, 'no_features')
        self.assertEqual(b.status, 'no_features')
        self.assertIsNone(a.e_px2)
        self.assertIsNone(b.e_px2)
        self.assertEqual(b.valid_points, 0)
        self.assertTrue(b.flow_ready)  # Dense flow can exist without GFTT corners.

    def test_auto_reinitialization_is_explicit_new_epoch(self):
        tracker = FarnebackTracker()
        packets = self.frame_sequence(3)
        first = tracker.process(packets[0])
        self.assertTrue(first.reference_changed)
        tracker.valid_mask[:] = False  # Simulate complete feature loss.
        second = tracker.process(packets[1])
        self.assertTrue(second.reference_changed)
        self.assertEqual(second.status, 'reference_reinitialized')
        self.assertEqual(second.reference_epoch, 2)
        self.assertEqual(second.reference_frame_id, 1)
        self.assertEqual(MotionSignalExtractor().process(second).e_px2, 0.0)

    def test_manual_reset_keeps_dense_flow_continuous(self):
        tracker = FarnebackTracker()
        packets = self.frame_sequence(3)
        tracker.process(packets[0])
        tracker.reset_reference()
        second = tracker.process(packets[1])
        self.assertTrue(second.reference_changed)
        self.assertEqual(second.status, 'manual_reference_reset')
        self.assertTrue(second.flow_xy is not None)
        self.assertEqual(second.reference_epoch, 2)
        self.assertEqual(MotionSignalExtractor().process(second).e_px2, 0.0)

    def test_logger_exact_frame_ids_and_field_snapshot(self):
        packets = self.frame_sequence(4)
        tracker = FarnebackTracker()
        signal = MotionSignalExtractor()
        with TemporaryDirectory() as d:
            with MotionCSVLogger(d, field_save_every=2, field_downsample=4) as logger:
                for p in packets:
                    obs = tracker.process(p)
                    out = signal.process(obs)
                    logger.write(obs, out)
            with (Path(d) / 'motion_summary.csv').open(newline='') as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual([int(r['frame_id']) for r in rows], list(range(4)))
            self.assertEqual(rows[0]['flow_ready'], '0')
            self.assertEqual(rows[0]['E_px2'], '0.000000')
            with (Path(d) / 'motion_tracks.csv').open(newline='') as fp:
                trackrows = list(csv.DictReader(fp))
            self.assertEqual(len(trackrows), 400)
            fields = list((Path(d) / 'flow_fields').glob('*.npy'))
            self.assertEqual(len(fields), 1)
            self.assertEqual(fields[0].name, 'flow_00000002.npy')
            self.assertEqual(np.load(fields[0]).shape, (60, 80, 2))

    def test_dashboard_returns_image_and_does_not_mutate_source(self):
        packet = self.frame_sequence(1)[0]
        before = packet.bgr.copy()
        obs = FarnebackTracker().process(packet)
        motion = MotionSignalExtractor().process(obs)
        dashboard = FlowDashboard()
        img = dashboard.render(packet, obs, motion, mirror_preview=True)
        self.assertEqual(img.shape, (510, 320, 3))
        np.testing.assert_array_equal(packet.bgr, before)

    def test_nonmonotonic_frame_id_is_rejected(self):
        packet = self.frame_sequence(1)[0]
        tracker = FarnebackTracker()
        tracker.process(packet)
        with self.assertRaises(ValueError):
            tracker.process(packet)


if __name__ == '__main__':
    unittest.main()
