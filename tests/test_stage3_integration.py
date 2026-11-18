"""One-source, two-module smoke test with a fake recognizer; no user weights needed."""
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

from modules.recognition.online_tsm import ActionOutput


ROOT = Path(__file__).resolve().parents[1]


class TwoModuleIntegrationTests(unittest.TestCase):
    def test_video_both_modules_share_frame_ids_without_real_checkpoint(self):
        import main as application
        import modules.recognition.online_tsm as recognition

        with TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            video = tmp / 'moving.avi'
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'),
                                     30.0, (320, 240))
            if not writer.isOpened():
                self.skipTest('OpenCV MJPG codec unavailable in this environment')
            rng = np.random.default_rng(13)
            gray = cv2.GaussianBlur(rng.integers(0, 256, (240, 320), np.uint8),
                                    (5, 5), 0)
            for frame_id in range(12):
                translated = cv2.warpAffine(
                    gray, np.float32([[1, 0, frame_id], [0, 1, 0]]), (320, 240),
                    borderMode=cv2.BORDER_REFLECT,
                )
                writer.write(cv2.cvtColor(translated, cv2.COLOR_GRAY2BGR))
            writer.release()

            cfg = yaml.safe_load((ROOT / 'config.yaml').read_text())
            cfg['logging']['run_root'] = str(tmp / 'runs')
            cfg_path = tmp / 'config.yaml'
            cfg_path.write_text(yaml.safe_dump(cfg))
            fake_checkpoint = tmp / 'fake.pt'
            fake_checkpoint.write_bytes(b'dummy for integration; NOT a TSM checkpoint')

            class FakeRecognizer:
                def __init__(self, *, checkpoint, classes, warmup_frames,
                             logit_avg_window, **kwargs):
                    self.checkpoint_path = Path(checkpoint)
                    self.model_dir = tmp
                    self.device = 'cpu'
                    self.classes = tuple(classes)
                    self.warmup_frames = warmup_frames
                    self.logit_avg_window = logit_avg_window
                    self.processed = 0
                    self.last_output = None
                def process(self, packet):
                    self.processed += 1
                    result = ActionOutput(
                        frame_id=packet.frame_id,
                        timestamp_s=packet.timestamp_s,
                        inference_index=self.processed,
                        ready=self.processed >= self.warmup_frames,
                        raw_logits=(float(packet.frame_id), 0.0),
                        raw_probabilities=(0.6, 0.4),
                        averaged_logits=None,
                        probabilities=None,
                        predicted_class=None,
                        inference_ms=0.1,
                    )
                    self.last_output = result
                    return result

            argv = [
                'main.py', '--config', str(cfg_path), '--mode', 'both',
                '--source', str(video), '--checkpoint', str(fake_checkpoint),
                '--no-display', '--max-frames', '12',
            ]
            with mock.patch.object(sys, 'argv', argv), \
                 mock.patch.object(recognition, 'OnlineTSMRecognizer', FakeRecognizer):
                application.main()

            run_dirs = list((tmp / 'runs').glob('run_*'))
            self.assertEqual(len(run_dirs), 1)
            run = run_dirs[0]
            with (run / 'motion_summary.csv').open(newline='') as f:
                motion = list(csv.DictReader(f))
            with (run / 'tsm_inference.csv').open(newline='') as f:
                actions = list(csv.DictReader(f))
            self.assertEqual([int(row['frame_id']) for row in motion], list(range(12)))
            self.assertEqual([int(row['frame_id']) for row in actions], [0, 4, 8])
            for row in actions:
                frame_id = int(row['frame_id'])
                self.assertAlmostEqual(float(row['timestamp_s']),
                                       float(motion[frame_id]['timestamp_s']))
            meta = json.loads((run / 'run_metadata.json').read_text())
            self.assertEqual(meta['mode'], 'both')
            self.assertIn('tracking', meta)
            self.assertIn('recognition', meta)
            self.assertIn('checkpoint_sha256', meta['recognition'])


if __name__ == '__main__':
    unittest.main()
