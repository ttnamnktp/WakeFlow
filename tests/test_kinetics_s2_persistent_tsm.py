"""Persistent temporal cache: identical Stage-2 contract, no replay of overlap."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from core.data_types import FramePacket
from modules.recognition.kinetics_s2.adapter import KineticsS2Adapter
from modules.recognition.kinetics_s2.roi.geometry import Box
from modules.recognition.kinetics_s2.segmentation.core import SegmentationResult


class ToyOnlineTSM:
    def __init__(self):
        self.calls = 0
        self.previous_cache_values = []
        self.input_shapes = []

    def __call__(self, tensor, *cache):
        self.calls += 1
        self.input_shapes.append(tuple(tensor.shape))
        self.previous_cache_values.append(float(cache[0].flatten()[0]))
        next_cache = [c + 1 for c in cache]
        return (torch.tensor([[float(self.calls), 0.0, -1.0]], device=tensor.device),
                *next_cache)


class FakeLoaded:
    def __init__(self):
        self.num_frames = 16
        self.last_k = 16
        self.classes = ["Squat", "Push-up", "Idle"]
        self.metadata = {"pretrained": "kinetics400_offline_tsm", "temporal_mode": "tsm",
                         "spatial_mode": "segmentation_fixed_roi"}
        self.model = ToyOnlineTSM()


class Detector:
    def __init__(self, *args, **kwargs):
        self.batches = []

    def detect(self, frames):
        self.batches.append(len(frames))
        return [[Box(8, 8, 50, 50)] for _ in frames]


class Segmenter:
    def __init__(self, *args, **kwargs):
        self.batches = []

    def segment(self, frames):
        self.batches.append(len(frames))
        result = []
        for frame in frames:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            mask[8:50, 8:50] = 255
            result.append(SegmentationResult(mask, (8, 8, 50, 50), 0.9, 1, None))
        return result


class TestPersistentTSM(TestCase):
    def test_persistent_temporal_cache_processes_only_new_frames(self):
        with TemporaryDirectory() as td:
            ckpt = Path(td) / "best.pt"
            ckpt.write_bytes(b"mock file")
            loaded = FakeLoaded()
            with mock.patch(
                "modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=loaded
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOPersonDetector", Detector
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOSegmentation", Segmenter
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.forward_clip",
                side_effect=AssertionError("offline forward_clip must not run in streaming mode")
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.normalize_rgb", wraps=__import__(
                    "modules.recognition.kinetics_s2.preprocess", fromlist=["normalize_rgb"]
                ).normalize_rgb
            ) as normalize:
                adapter = KineticsS2Adapter(
                    checkpoint=str(ckpt), detector_weights="dummy", segmentation_weights="dummy",
                    device="cpu", detector_device="cpu", hop_frames=4,
                    persistent_tsm_cache=True,
                )
                events = []
                for i in range(24):
                    raw = np.full((64, 64, 3), i, dtype=np.uint8)
                    packet = FramePacket(i, i / 8, raw.copy())
                    events.extend(adapter.process(packet))
                    np.testing.assert_array_equal(packet.bgr, raw)

                # Outputs at 16,20,24 sampled frames. Only new samples forwarded.
                self.assertEqual([ev.frame_id for ev in events], [15, 19, 23])
                self.assertEqual(loaded.model.calls, 24)
                self.assertEqual(normalize.call_count, 24)
                self.assertEqual(adapter.detector.batches, [16, 4, 4])
                self.assertEqual(adapter.segmenter.batches, [16, 4, 4])
                self.assertEqual(loaded.model.input_shapes, [(1, 3, 224, 224)] * 24)
                self.assertEqual(loaded.model.previous_cache_values, list(map(float, range(24))))
                self.assertEqual([round(e.payload.mean_logits[0], 3) for e in events],
                                 [8.5, 12.5, 16.5])
                self.assertEqual([e.payload.window_start_s for e in events], [0, 0.5, 1.0])
                self.assertEqual(adapter.metadata()["persistent_tsm_cache"], True)

    def test_offline_matched_default_remains_available(self):
        # Default False matters: previous offline comparison tests rely on this.
        with TemporaryDirectory() as td:
            ckpt = Path(td) / "best.pt"
            ckpt.write_bytes(b"mock file")
            with mock.patch(
                "modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=FakeLoaded()
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOPersonDetector", Detector
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.YOLOSegmentation", Segmenter
            ), mock.patch(
                "modules.recognition.kinetics_s2.adapter.forward_clip",
                return_value=torch.tensor([[3., 0., -1.]])
            ) as forward:
                adapter = KineticsS2Adapter(checkpoint=str(ckpt),
                                            detector_weights="dummy", segmentation_weights="dummy",
                                            device="cpu", hop_frames=4)
                for i in range(20):
                    adapter.process(FramePacket(i, i / 8, np.full((64, 64, 3), i, np.uint8)))
                self.assertEqual(forward.call_count, 2)
                self.assertEqual(adapter.metadata()["persistent_tsm_cache"], False)
                for call in forward.call_args_list:
                    self.assertEqual(tuple(call.args[1].shape), (1, 16, 3, 224, 224))
