"""Small offline tests; no webcam or user checkpoint required.
Run from project root: python -m unittest discover -s tests -v
"""
import csv
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.data_types import FramePacket
from core.frame_manager import FrameManager


class CoreTests(unittest.TestCase):
    def test_tsm_scheduler_8hz_from_30fps(self):
        manager = FrameManager(tsm_target_fps=8)
        selected = [i for i in range(30)
                    if manager.should_run_tsm(
                        FramePacket(i, i / 30.0, np.zeros((2, 2, 3), np.uint8)))]
        self.assertEqual(selected, [0, 4, 8, 12, 15, 19, 23, 27])


class TSMTests(unittest.TestCase):
    def test_preprocess_shape_and_input_untouched(self):
        import torch
        from modules.recognition.preprocessing import preprocess_tsm
        img = np.zeros((240, 320, 3), dtype=np.uint8)
        img[:, :, 0] = 20
        img[:, :, 1] = 40
        img[:, :, 2] = 200
        before = img.copy()
        tensor = preprocess_tsm(img, torch.device('cpu'))
        self.assertEqual(tuple(tensor.shape), (1, 3, 224, 224))
        np.testing.assert_array_equal(img, before)
        # First RGB channel is originally the BGR red channel (index 2).
        expected = (200 / 255.0 - 0.485) / 0.229
        self.assertAlmostEqual(float(tensor[0, 0, 112, 112]), expected, places=4)

    def test_8_logit_average_and_warmup_are_separate_from_cache(self):
        import torch
        from modules.recognition.online_tsm import OnlineTSMRecognizer, CACHE_SHAPES

        class FakeModel:
            def __init__(self):
                self.i = 0
            def __call__(self, x, *cache):
                self.i += 1
                # Latest logits vary; model always returns its previous cache.
                return (torch.tensor([[float(self.i), 0.0]]), *cache)

        recognizer = OnlineTSMRecognizer.__new__(OnlineTSMRecognizer)
        recognizer.device = torch.device('cpu')
        recognizer.model = FakeModel()
        recognizer.cache = [torch.zeros(1, *shape) for shape in CACHE_SHAPES]
        recognizer.classes = ('Squat', 'Push-up')
        recognizer.warmup_frames = 16
        recognizer.logit_avg_window = 8
        recognizer.logit_history = deque(maxlen=8)
        recognizer.processed = 0
        recognizer.last_output = None
        packet = FramePacket(0, 0.0, np.zeros((256, 256, 3), np.uint8))
        for i in range(1, 17):
            result = recognizer.process(packet)
            self.assertAlmostEqual(result.raw_logits[0], float(i))
            self.assertEqual(result.ready, i >= 16)
            self.assertEqual(len(recognizer.cache), len(CACHE_SHAPES))
            if i < 16:
                self.assertIsNone(result.averaged_logits)
        self.assertAlmostEqual(result.averaged_logits[0], sum(range(9, 17)) / 8)
        self.assertEqual(result.predicted_class, 'Squat')

    def test_csv_one_row_per_inference(self):
        from modules.recognition.online_tsm import ActionOutput
        from experiment_logger.signal_logger import TSMCSVLogger
        with TemporaryDirectory() as d:
            path = Path(d) / 'tsm_inference.csv'
            with TSMCSVLogger(path) as logger:
                logger.write(ActionOutput(
                    frame_id=4, timestamp_s=0.125, inference_index=2,
                    raw_logits=(0.2, 0.4), raw_probabilities=(0.45, 0.55),
                    averaged_logits=None, probabilities=None,
                    predicted_class=None, ready=False, inference_ms=5.0))
            with path.open(newline='') as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['frame_id'], '4')
            self.assertEqual(rows[0]['avg_squat_logit'], '')
            self.assertEqual(rows[0]['raw_squat_logit'], '0.2')


if __name__ == '__main__':
    unittest.main()
