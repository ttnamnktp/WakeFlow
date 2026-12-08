"""Stage-2 FeatureModule: E5/S2 16-frame Fixed ROI and optional persistent TSM cache.

Offline-matched (default): each complete 16-frame window is reprocessed with a
fresh TSM cache, as in training/evaluation. Persistent mode is opt-in: process
only new sampled frames with the *current window's* fixed ROI and keep causal
TSM buffers and the last 16 logits across windows, like streaming Online TSM.

Important: fixed ROIs can change between consecutive windows. Persistent TSM
cache then mixes features from different spatial coordinate systems. This is a
speed/accuracy tradeoff and DOES NOT exactly reproduce offline training.

YOLO detection boxes (when enabled) and full-frame masks are cached per sampled
frame ID. No future frames are read and no asynchronous worker is used.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from core.data_types import FramePacket
from core.signal_event import SignalEvent

from .models.factory import forward_clip, fresh_cache, load_checkpoint
from .preprocess import normalize_rgb
from .roi.detector import YOLOPersonDetector
from .roi.geometry import Box, select_target_boxes
from .roi.backends import is_plausible_box
from .segmentation.core import YOLOSegmentation, apply_roi_mask, letterbox_binary_mask


@dataclass(frozen=True)
class KineticsS2Output:
    predicted_class: str
    confidence: float
    probabilities: tuple[float, ...]
    classes: tuple[str, ...]
    mean_logits: tuple[float, ...]
    window_start_s: float
    window_end_s: float
    roi_fallback: str | None
    segmentation_fallback_frames: int
    inference_ms: float


def _torch_device(value: str) -> torch.device:
    if value == "auto":
        value = ("mps" if torch.backends.mps.is_available()
                 else "cuda" if torch.cuda.is_available() else "cpu")
    if value not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Unsupported model device: {value}")
    if value == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(value)


class KineticsS2Adapter:
    """Window-based S2 inference. Configure from feature_pipeline.modules.

    Parameters are intentionally explicit and match the S2 training pipeline:
    * YOLO Detection boxes (or optionally YOLO-seg person boxes) are filtered
      for plausibility and tracked within the sampled window, then unioned
      and grown by 15% for a fixed clip ROI.
    * YOLO11s-seg selects the largest person independently per frame. Missing
      or out-of-ROI masks fall back to the unmasked fixed ROI (P1).
    * Image inputs are RGB (224,224), gray=114, ImageNet normalized.
    * Default: fresh TSM cache per window (offline-matched, 16 logits).
    * persistent_tsm_cache=True: retain TSM cache across windows and average
      the last 16 *streaming* frame logits, without replaying overlap.
    """

    def __init__(self, *, checkpoint: str,
                 detector_weights: str, segmentation_weights: str,
                 device: str = "auto", detector_device: str = "cpu",
                 hop_frames: int = 4, imgsz: int = 640,
                 detector_conf: float = 0.15, segmentation_conf: float = 0.15,
                 roi_margin: float = 0.15,
                 min_area_ratio: float = 0.035,
                 min_side_ratio: float = 0.08,
                 min_selected_ratio: float = 0.50,
                 detector_batch: int = 4, segmentation_batch: int = 2,
                 topic: str = "action.kinetics_s2",
                 persistent_tsm_cache: bool = False,
                 roi_from_segmentation: bool = False):
        if hop_frames < 1:
            raise ValueError("hop_frames must be positive")
        if not 0 <= min_selected_ratio <= 1:
            raise ValueError("min_selected_ratio must be in [0,1]")
        if roi_margin < 0 or min_area_ratio < 0 or min_side_ratio < 0:
            raise ValueError("ROI geometry thresholds must be nonnegative")
        self.checkpoint_path = Path(checkpoint).expanduser()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Trained Kinetics E5/S2 checkpoint is missing: {self.checkpoint_path}. "
                                    "The official Kinetics-400 pretrained .pth is NOT a trained exercise head.")
        self.device = _torch_device(device)
        self.loaded = load_checkpoint(self.checkpoint_path, self.device)
        meta = self.loaded.metadata
        if (meta.get("pretrained") != "kinetics400_offline_tsm" or
                meta.get("temporal_mode") != "tsm" or
                meta.get("spatial_mode") != "segmentation_fixed_roi" or
                tuple(self.loaded.classes) != ("Squat", "Push-up", "Idle") or
                self.loaded.num_frames != 16 or self.loaded.last_k != 16):
            raise ValueError("Checkpoint is not a compatible trained E5/S2 16-frame "
                             "Kinetics/TSM/MLP classifier. Do not mix with Jester/P0/P1/S1.")
        # Optional optimization: reuse the PERSON box already returned by
        # YOLO-seg to form the 16-frame fixed ROI. This avoids loading/running
        # an independent detector. It can change ROIs vs the E5/S2 training
        # preprocessing (which used YOLO11s detection), so leave off by default.
        self.roi_from_segmentation = bool(roi_from_segmentation)
        self.detector = (None if self.roi_from_segmentation else YOLOPersonDetector(
            detector_weights, device=detector_device,
            confidence=detector_conf, imgsz=imgsz, batch_size=detector_batch))
        self.segmenter = YOLOSegmentation(
            segmentation_weights, device=detector_device,
            conf=segmentation_conf, imgsz=imgsz, batch_size=segmentation_batch)
        self.margin = float(roi_margin)
        self.min_area_ratio = float(min_area_ratio)
        self.min_side_ratio = float(min_side_ratio)
        self.min_selected_ratio = float(min_selected_ratio)
        self.hop_frames = int(hop_frames)
        self.topic = topic
        self.persistent_tsm_cache = bool(persistent_tsm_cache)
        # Streaming-only state. Cache stays on model device; logits have no
        # autograd graph because inference uses torch.inference_mode().
        self._tsm_cache = None
        self._stream_logits = deque(maxlen=self.loaded.last_k)
        self._last_stream_frame_id = None
        self._window = deque(maxlen=16)
        self._seen = 0
        self._last_frame_id = None
        self._last_timestamp = None
        # Cache *raw-frame* YOLO results, never ROI-projected masks.
        # The ROI may differ between consecutive overlapping windows.
        self._detection_cache = {}
        self._segmentation_cache = {}

    def process(self, frame: FramePacket) -> list[SignalEvent[KineticsS2Output]]:
        if (self._last_frame_id is not None and frame.frame_id <= self._last_frame_id):
            raise ValueError("Frame IDs must increase")
        if (self._last_timestamp is not None and frame.timestamp_s < self._last_timestamp):
            raise ValueError("Timestamps must not go backwards")
        self._last_frame_id, self._last_timestamp = frame.frame_id, frame.timestamp_s
        self._window.append(frame)
        self._seen += 1
        if len(self._window) < 16 or (self._seen - 16) % self.hop_frames:
            return []
        return [self._infer_window(tuple(self._window))]

    def _infer_window(self, packets: tuple[FramePacket, ...]) -> SignalEvent[KineticsS2Output]:
        # Optional diagnostic only. No behavior changes when disabled.
        profile = os.environ.get("WAKEFLOW_PROFILE_S2") == "1"

        def synchronize():
            # MPS operations can be asynchronous. Synchronize at phase boundaries
            # so elapsed times represent completed GPU work, not dispatch time.
            if profile and torch.backends.mps.is_available():
                torch.mps.synchronize()
            if profile and torch.cuda.is_available():
                torch.cuda.synchronize()

        synchronize()
        start = perf_counter()
        last_mark = start
        timings_ms = {}

        def mark(phase):
            nonlocal last_mark
            if not profile:
                return
            synchronize()
            now = perf_counter()
            timings_ms[phase] = (now - last_mark) * 1000.0
            last_mark = now

        frames = [p.bgr for p in packets]
        height, width = frames[0].shape[:2]
        if any(f.shape[:2] != (height,width) for f in frames):
            raise ValueError("Frame resolution changed within a fixed-ROI window")
        # YOLO results are cached by original sampled frame ID, independent
        # of the fixed ROI. Each window can therefore re-use overlapping frames.
        missing_det = []
        if self.roi_from_segmentation:
            # Segmentation already returns the largest person's full-frame box.
            # Use these boxes as the fixed-ROI candidates; skip YOLO Detection.
            missing_seg = [p for p in packets if p.frame_id not in self._segmentation_cache]
            if missing_seg:
                new_masks = self.segmenter.segment([p.bgr for p in missing_seg])
                if len(new_masks) != len(missing_seg):
                    raise ValueError("Segmenter must return one mask per frame")
                self._segmentation_cache.update(
                    (p.frame_id, result) for p, result in zip(missing_seg, new_masks)
                )
            detected_masks = [self._segmentation_cache[p.frame_id] for p in packets]
            groups = []
            for result in detected_masks:
                if result.box is None:
                    groups.append([])
                    continue
                x1, y1, x2, y2 = result.box
                groups.append([Box(float(x1), float(y1), float(x2), float(y2),
                                   float(result.confidence or 0.0))])
            timings_ms["detect"] = 0.0
            mark("segment")
        else:
            missing_det = [p for p in packets if p.frame_id not in self._detection_cache]
            if missing_det:
                new_groups = self.detector.detect([p.bgr for p in missing_det])
                if len(new_groups) != len(missing_det):
                    raise ValueError("Detector must return one candidate list per frame")
                self._detection_cache.update(
                    (p.frame_id, group) for p, group in zip(missing_det, new_groups)
                )
            groups = [self._detection_cache[p.frame_id] for p in packets]
            mark("detect")

        candidates = [[b for b in group if is_plausible_box(
            b, width, height, self.min_area_ratio, self.min_side_ratio)]
            for group in groups]
        selected = select_target_boxes(candidates, width, height)
        # Same fixed-ROI union across the current 16 sampled frames.
        from .roi.geometry import create_roi_sequences
        coverage = sum(b is not None for b in selected) / len(selected)
        if coverage == 0:
            roi = Box(0,0,width,height)
            roi_fallback = "no_accepted_detections"
        elif coverage < self.min_selected_ratio:
            roi = Box(0,0,width,height)
            roi_fallback = "insufficient_detection_coverage"
        else:
            roi = create_roi_sequences(selected,width,height,margin=self.margin)["fixed"][0]
            roi_fallback = None
        mark("roi")

        if not self.roi_from_segmentation:
            missing_seg = [p for p in packets if p.frame_id not in self._segmentation_cache]
            if missing_seg:
                new_masks = self.segmenter.segment([p.bgr for p in missing_seg])
                if len(new_masks) != len(missing_seg):
                    raise ValueError("Segmenter must return one mask per frame")
                self._segmentation_cache.update(
                    (p.frame_id, result) for p, result in zip(missing_seg, new_masks)
                )
            detected_masks = [self._segmentation_cache[p.frame_id] for p in packets]
            mark("segment")
        # Bound both caches to the active sampled window (16 original frames).
        active_ids = {p.frame_id for p in packets}
        for cache in (self._detection_cache, self._segmentation_cache):
            for old_id in list(cache):
                if old_id not in active_ids:
                    del cache[old_id]
        # A finished window always defines one Fixed ROI across its 16 frames.
        # In persistent mode, only its new sampled frames are fed to TSM, using
        # this window ROI. Earlier frame logits/temporal features are NOT replayed.
        stream_packets = ([p for p in packets if self._last_stream_frame_id is None
                           or p.frame_id > self._last_stream_frame_id]
                          if self.persistent_tsm_cache else list(packets))
        stream_ids = {p.frame_id for p in stream_packets}
        xs = []
        missing_masks = 0
        for packet, detection in zip(packets, detected_masks):
            roi_mask = (letterbox_binary_mask(detection.mask, roi)
                        if detection.mask is not None else None)
            if roi_mask is None or not np.any(roi_mask):
                roi_mask = None
                missing_masks += 1
            # Count fallback frames for the full current window, but do heavy
            # crop/normalize/device transfer only for previously unseen frames.
            if packet.frame_id in stream_ids:
                rgb = apply_roi_mask(packet.bgr, roi, roi_mask)
                xs.append(normalize_rgb(rgb))
        if not xs:
            raise RuntimeError("No new sampled frames available for TSM")
        clip = torch.stack(xs, dim=0).unsqueeze(0).to(self.device)
        mark("preprocess")
        with torch.inference_mode():
            if self.persistent_tsm_cache:
                if self._tsm_cache is None:
                    self._tsm_cache = fresh_cache(clip.shape[0], clip.device, clip.dtype)
                for i in range(clip.shape[1]):
                    frame_logits, *next_cache = self.loaded.model(
                        clip[:, i], *self._tsm_cache
                    )
                    self._tsm_cache = next_cache
                    self._stream_logits.append(frame_logits)
                # Identical LAST_K logit-averaging rule, but the logits were
                # computed causally with persistent temporal features.
                logits = torch.stack(tuple(self._stream_logits), dim=0).mean(dim=0)
                self._last_stream_frame_id = stream_packets[-1].frame_id
            else:
                logits = forward_clip(self.loaded.model, clip, self.loaded.last_k)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            raw = logits[0].cpu().numpy()
        mark("tsm")
        best = int(np.argmax(probs))
        output = KineticsS2Output(
            predicted_class=self.loaded.classes[best],
            confidence=float(probs[best]),
            probabilities=tuple(float(v) for v in probs),
            classes=tuple(self.loaded.classes),
            mean_logits=tuple(float(v) for v in raw),
            window_start_s=packets[0].timestamp_s,
            window_end_s=packets[-1].timestamp_s,
            roi_fallback=roi_fallback,
            segmentation_fallback_frames=missing_masks,
            inference_ms=(perf_counter()-start)*1000,
        )
        mark("output")
        if profile:
            print(
                "[E5-S2 profile] new_det={} new_seg={} new_tsm={} mode={} | "
                "detect={:.0f} roi={:.0f} segment={:.0f} "
                "preprocess={:.0f} tsm={:.0f} output={:.0f} | total={:.0f} ms".format(
                    len(missing_det), len(missing_seg), len(stream_packets),
                    "persistent" if self.persistent_tsm_cache else "windowed",
                    timings_ms["detect"], timings_ms["roi"],
                    timings_ms["segment"], timings_ms["preprocess"],
                    timings_ms["tsm"], timings_ms["output"],
                    sum(timings_ms.values()),
                ),
                flush=True,
            )
        return SignalEvent(topic=self.topic,
                           frame_id=packets[-1].frame_id,
                           timestamp_s=packets[-1].timestamp_s,
                           payload=output)

    def metadata(self) -> dict:
        return {"checkpoint": str(self.checkpoint_path),
                "pretrained": self.loaded.metadata.get("pretrained"),
                "spatial_mode": self.loaded.metadata.get("spatial_mode"),
                "target_classes": tuple(self.loaded.classes),
                "window_frames": 16, "hop_frames": self.hop_frames,
                "persistent_tsm_cache": self.persistent_tsm_cache,
                "roi_from_segmentation": self.roi_from_segmentation}
