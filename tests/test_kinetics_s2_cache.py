"""Regression: reuse YOLO outputs across overlapping E5/S2 16-frame windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from core.data_types import FramePacket
from modules.recognition.kinetics_s2.adapter import KineticsS2Adapter
from modules.recognition.kinetics_s2.roi.geometry import Box
from modules.recognition.kinetics_s2.segmentation.core import SegmentationResult


class FakeLoaded:
    def __init__(self):
        self.num_frames = 16
        self.last_k = 16
        self.classes = ["Squat", "Push-up", "Idle"]
        self.metadata = {
            "pretrained": "kinetics400_offline_tsm",
            "temporal_mode": "tsm",
            "spatial_mode": "segmentation_fixed_roi",
        }
        self.model = object()


class RecordingDetector:
    def __init__(self, *args, **kwargs):
        self.batches = []

    def detect(self, frames):
        self.batches.append([int(frame[0, 0, 0]) for frame in frames])
        return [[Box(8, 8, 50, 50)] for _ in frames]


class RecordingSegmenter:
    def __init__(self, *args, **kwargs):
        self.batches = []

    def segment(self, frames):
        self.batches.append([int(frame[0, 0, 0]) for frame in frames])
        outputs = []
        for frame in frames:
            # Missing mask is tied to FRAME ID, not position in the batch.
            if int(frame[0, 0, 0]) == 0:
                outputs.append(SegmentationResult(None, None, None, 0, "no_person_mask"))
            else:
                mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                mask[8:50, 8:50] = 255
                outputs.append(SegmentationResult(mask, (8, 8, 50, 50), 0.9, 1, None))
        return outputs


class TestKineticsS2Cache(TestCase):
    def test_only_new_frames_pass_through_yolo_and_roi_remains_windowed(self):
        with TemporaryDirectory() as td:
            checkpoint = Path(td) / "best.pt"
            checkpoint.write_bytes(b"mock checkpoint")
            with mock.patch(
                "modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=FakeLoaded()
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOPersonDetector", RecordingDetector
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOSegmentation", RecordingSegmenter
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.forward_clip", return_value=torch.tensor([[3., 0., -1.]])
            ) as model_forward:
                adapter = KineticsS2Adapter(
                    checkpoint=str(checkpoint),
                    detector_weights="dummy", segmentation_weights="dummy",
                    device="cpu", detector_device="cpu", hop_frames=4
                )
                events = []
                for i in range(20):
                    raw = np.full((64, 64, 3), i, dtype=np.uint8)
                    packet = FramePacket(i, i / 8, raw.copy())
                    events.extend(adapter.process(packet))
                    np.testing.assert_array_equal(packet.bgr, raw)

                self.assertEqual(adapter.detector.batches, [list(range(16)), list(range(16, 20))])
                self.assertEqual(adapter.segmenter.batches, [list(range(16)), list(range(16, 20))])
                self.assertEqual([event.frame_id for event in events], [15, 19])
                self.assertEqual(events[0].payload.segmentation_fallback_frames, 1)
                self.assertEqual(events[1].payload.segmentation_fallback_frames, 0)
                self.assertEqual([event.payload.predicted_class for event in events], ["Squat", "Squat"])
                self.assertEqual(events[0].payload.window_start_s, 0)
                self.assertEqual(events[1].payload.window_start_s, 4 / 8)
                self.assertEqual(set(adapter._detection_cache), set(range(4, 20)))
                self.assertEqual(set(adapter._segmentation_cache), set(range(4, 20)))
                self.assertEqual(model_forward.call_count, 2)
                for call in model_forward.call_args_list:
                    clip = call.args[1]
                    self.assertEqual(tuple(clip.shape), (1, 16, 3, 224, 224))
