"""Dependency-free (no YOLO inference) stage-2 plugin behavior tests."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np
import torch

from core.data_types import FramePacket
from core.module_registry import configured_modules
from core.pipeline import FeaturePipeline
from modules.recognition.kinetics_s2.adapter import KineticsS2Adapter
from modules.recognition.kinetics_s2.roi.geometry import Box
from modules.recognition.kinetics_s2.segmentation.core import SegmentationResult


class FakeLoaded:
    def __init__(self):
        self.num_frames = 16
        self.last_k = 16
        self.classes = ["Squat", "Push-up", "Idle"]
        self.metadata = {"pretrained": "kinetics400_offline_tsm",
                         "temporal_mode": "tsm",
                         "spatial_mode": "segmentation_fixed_roi"}
        self.model = object()


class FakeDetector:
    def __init__(self, *args, **kwargs):
        self.calls = 0
    def detect(self, frames):
        self.calls += 1
        # 40x40 box, far larger than .035 area threshold for 64x64 frames.
        return [[Box(8, 8, 50, 50)] for _ in frames]


class FakeSegmenter:
    def __init__(self, *args, **kwargs):
        self.calls = 0
    def segment(self, frames):
        self.calls += 1
        result=[]
        for i, frame in enumerate(frames):
            mask=np.zeros(frame.shape[:2], dtype=np.uint8)
            mask[8:50,8:50]=255
            if i==0:  # exactly one fallback
                result.append(SegmentationResult(None,None,None,0,"no_person_mask"))
            else:
                result.append(SegmentationResult(mask,(8,8,50,50),0.9,1,None))
        return result


class TestKineticsS2Adapter(TestCase):
    def _patch_deps(self):
        return (mock.patch("modules.recognition.kinetics_s2.adapter.load_checkpoint",return_value=FakeLoaded()),
                mock.patch("modules.recognition.kinetics_s2.adapter.YOLOPersonDetector",FakeDetector),
                mock.patch("modules.recognition.kinetics_s2.adapter.YOLOSegmentation",FakeSegmenter),
                mock.patch("modules.recognition.kinetics_s2.adapter.forward_clip",return_value=torch.tensor([[3.,0.,-1.]])))

    def test_registered_plugin_emits_sparse_events_and_does_not_mutate_frame(self):
        with TemporaryDirectory() as td:
            checkpoint=Path(td)/"best.pt";checkpoint.write_bytes(b"mock file")
            a,b,c,d=self._patch_deps()
            with a,b,c,d:
                cfg={"feature_pipeline":{"modules":[{
                    "name":"kinetics_s2", "class":"modules.recognition.kinetics_s2.adapter:KineticsS2Adapter",
                    "enabled":True,"target_fps":8,"params":{
                      "checkpoint":str(checkpoint),
                      "detector_weights":"unused_yolo.pt",
                      "segmentation_weights":"unused_seg.pt",
                      "device":"cpu","hop_frames":4}}]}}
                pipeline=FeaturePipeline(configured_modules(cfg))
                events=[]
                original=np.full((64,64,3),200,dtype=np.uint8)
                for i in range(65):
                    frame=FramePacket(i,i/32,original.copy())
                    events.extend(pipeline.process_frame(frame))
                    np.testing.assert_array_equal(frame.bgr,original)
                # 8 FPS, video 32 FPS: sampled at 0,4,...,64 => 17 samples.
                # First output at sampled #16 => source frame 60.
                self.assertEqual(len(events),1)
                result=events[0]
                self.assertEqual(result.topic,"action.kinetics_s2")
                self.assertEqual(result.frame_id,60)
                self.assertEqual(result.payload.predicted_class,"Squat")
                self.assertEqual(result.payload.segmentation_fallback_frames,1)
                self.assertEqual(result.payload.classes,("Squat","Push-up","Idle"))
                self.assertEqual(pipeline.store.latest("action.kinetics_s2"),result)

    def test_rejects_mismatched_training_metadata(self):
        with TemporaryDirectory() as td:
            checkpoint=Path(td)/"best.pt";checkpoint.write_bytes(b"fake")
            fake=FakeLoaded(); fake.metadata["pretrained"]="jester"
            with mock.patch("modules.recognition.kinetics_s2.adapter.load_checkpoint", return_value=fake):
                with self.assertRaisesRegex(ValueError,"not a compatible trained E5/S2"):
                    KineticsS2Adapter(checkpoint=str(checkpoint),
                                     detector_weights="dummy",segmentation_weights="dummy",
                                     device="cpu")

    def test_missing_trained_checkpoint_fails_before_loading_models(self):
        with self.assertRaisesRegex(FileNotFoundError,"Trained Kinetics E5/S2"):
            KineticsS2Adapter(checkpoint="/definitely/not/here/best.pt",
                             detector_weights="none",segmentation_weights="none",device="cpu")
