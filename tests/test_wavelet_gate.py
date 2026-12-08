"""Regression tests for WaveletCounter rejecting nonperiodic motion."""
import unittest
from types import SimpleNamespace

import numpy as np

from core.signal_event import SignalEvent
from modules.tracking.differential_flow_adapter import DifferentialFlowOutput
from reasoning.wavelet_counter import WaveletCounter


class WaveletGateTests(unittest.TestCase):
    def run_signal(self, mode):
        counter = WaveletCounter(bootstrap_from_start=False)
        rng = np.random.default_rng(2)
        outputs = []
        for i in range(180):
            t = i / 10.0
            maps = np.zeros((6, 12, 16), dtype=np.float32)
            if mode == 'periodic':
                maps[0, 3:9, 4:12] = np.sin(2 * np.pi * .6 * t)
            elif mode == 'noise':
                maps[0, 3:9, 4:12] = rng.normal(0, 1, (6, 8))
            event = SignalEvent(
                topic='flow.differential',
                frame_id=i,
                timestamp_s=t,
                payload=DifferentialFlowOutput(maps=maps),
            )
            outputs += counter.process(SimpleNamespace(feature_events=[event]))
        return counter, outputs

    def test_still_does_not_count(self):
        counter, outputs = self.run_signal('still')
        self.assertEqual(counter.cumulative_cycles, 0.0)
        self.assertFalse(any(e.payload.periodic_gate_passed for e in outputs))

    def test_random_motion_does_not_count(self):
        counter, outputs = self.run_signal('noise')
        self.assertTrue(any(e.payload.status == 'estimated' for e in outputs))
        self.assertEqual(counter.cumulative_cycles, 0.0)
        self.assertFalse(any(e.payload.periodic_gate_passed for e in outputs))

    def test_periodic_motion_does_count(self):
        counter, outputs = self.run_signal('periodic')
        self.assertTrue(any(e.payload.periodic_gate_passed for e in outputs))
        self.assertGreater(counter.cumulative_cycles, 3)


if __name__ == '__main__':
    unittest.main()
