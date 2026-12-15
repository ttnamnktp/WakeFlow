"""Optional single-model ROI: YOLO-seg supplies both masks and fixed-ROI boxes."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from core.data_types import FramePacket
from modules.recognition.kinetics_s2.adapter import KineticsS2Adapter
from modules.recognition.kinetics_s2.segmentation.core import SegmentationResult


class FakeOnlineTSM:
    def __init__(self):
        self.calls = 0

    def __call__(self, x, *cache):
        self.calls += 1
        return (torch.tensor([[2.0, 0.0, -1.0]]), *[c + 1 for c in cache])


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
        self.model = FakeOnlineTSM()


class OnlySegmenter:
    def __init__(self, *args, **kwargs):
        self.batches = []

    def segment(self, frames):
        self.batches.append(len(frames))
        out = []
        for f in frames:
            h, w = f.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[8:50, 8:50] = 255
            out.append(SegmentationResult(mask, (8, 8, 50, 50), 0.9, 1, None))
        return out


class TestSharedRoi(TestCase):
    def test_segmentation_boxes_skip_detector_and_keep_stream_cache(self):
        with TemporaryDirectory() as td:
            ckpt = Path(td) / "best.pt"
            ckpt.write_bytes(b"mock checkpoint")
            loaded = FakeLoaded()
            with mock.patch(
                "modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=loaded
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOPersonDetector",
                side_effect=AssertionError("The separate detector must not be constructed")
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOSegmentation", OnlySegmenter
            ):
                adapter = KineticsS2Adapter(
                    checkpoint=str(ckpt), detector_weights="not-needed",
                    segmentation_weights="mock-seg", device="cpu",
                    roi_from_segmentation=True, persistent_tsm_cache=True, hop_frames=4
                )
                events=[]
                for i in range(24):
                    frame=FramePacket(i, i/8, np.full((64,64,3), i, dtype=np.uint8))
                    events.extend(adapter.process(frame))
                self.assertIsNone(adapter.detector)
                self.assertEqual(adapter.segmenter.batches, [16, 4, 4])
                self.assertEqual(loaded.model.calls, 24)
                self.assertEqual([e.frame_id for e in events], [15, 19, 23])
                self.assertEqual([e.payload.roi_fallback for e in events], [None, None, None])
                self.assertEqual(adapter.metadata()["roi_from_segmentation"], True)

    def test_segmentation_no_person_has_full_frame_fallback(self):
        class EmptySegmenter(OnlySegmenter):
            def segment(self, frames):
                self.batches.append(len(frames))
                return [SegmentationResult(None, None, None, 0, "no_person_mask") for _ in frames]
        with TemporaryDirectory() as td:
            ckpt = Path(td) / "best.pt"
            ckpt.write_bytes(b"mock checkpoint")
            with mock.patch(
                "modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=FakeLoaded()
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOPersonDetector",
                side_effect=AssertionError("Detector should be absent")
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOSegmentation", EmptySegmenter
            ):
                adapter = KineticsS2Adapter(
                    checkpoint=str(ckpt), detector_weights="not-needed",
                    segmentation_weights="mock-seg", device="cpu",
                    roi_from_segmentation=True, persistent_tsm_cache=True, hop_frames=4
                )
                events=[]
                for i in range(16):
                    events.extend(adapter.process(FramePacket(i, i/8, np.zeros((64,64,3),np.uint8))))
                self.assertEqual(events[0].payload.roi_fallback, "no_accepted_detections")
                self.assertEqual(events[0].payload.segmentation_fallback_frames, 16)
