"""Online MobileNetV2-TSM inference, independent of webcam and UI.

Inherited behavior from user's standalone demo:
  * MobileNetV2(n_class=2) with checkpoint['model']
  * ten explicit temporal cache tensors (Online TSM architecture)
  * run only when FrameManager schedules an input
  * first 16 TSM calls warm up the model
  * average the last 8 *inference logits* for displayed prediction

Raw logits are returned on EVERY TSM inference, including warm-up.
The averaging window is optional postprocessing; the cache is architectural.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence
import sys
import time

import torch

from core.data_types import FramePacket
from modules.recognition.preprocessing import preprocess_tsm

# Inherited verbatim from original standalone TSM demonstration.
CACHE_SHAPES = [
    (3, 56, 56), (4, 28, 28), (4, 28, 28),
    (8, 14, 14), (8, 14, 14), (8, 14, 14),
    (12, 14, 14), (12, 14, 14),
    (20, 7, 7), (20, 7, 7),
]


@dataclass(frozen=True)
class ActionOutput:
    """One result for ONE actual TSM inference, not every camera frame."""
    frame_id: int
    timestamp_s: float
    inference_index: int
    raw_logits: tuple[float, float]
    raw_probabilities: tuple[float, float]
    averaged_logits: Optional[tuple[float, float]]
    probabilities: Optional[tuple[float, float]]
    predicted_class: Optional[str]
    ready: bool
    inference_ms: float


class OnlineTSMRecognizer:
    def __init__(
        self,
        tsm_dir: str | Path, # Đường dẫn chứa code kiến trúc TSM
        checkpoint: str | Path, # Đường dẫn weights đã huấn luyện
        *,
        classes: Sequence[str] = ('Squat', 'Push-up'), # Danh sách nhãn dự đoán
        warmup_frames: int = 16, # Số lần inference trước khi bắt đầu công bố dự đoán
        logit_avg_window: int = 8, # Số logits gần nhất dùng để lấy trung bình
        device: str = 'auto', # CPU, CUDA hoặc MPS
    ):
        if len(classes) != 2:
            raise ValueError('Current checkpoint expects exactly two classes')
        if warmup_frames < 1 or logit_avg_window < 1:
            raise ValueError('warmup_frames and logit_avg_window must be >= 1')

        self.classes = tuple(classes)
        self.warmup_frames = warmup_frames
        self.logit_avg_window = logit_avg_window
        self.model_dir = Path(tsm_dir).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint).expanduser().resolve()

        #### Load mô hình và load checkpoint
        model_file = self.model_dir / 'mobilenet_v2_tsm.py'
        if not model_file.is_file():
            raise FileNotFoundError(
                f'Missing {model_file}. Use --tsm-dir pointing to your '
                'existing online_demo folder, or copy the original '
                'mobilenet_v2_tsm.py into modules/recognition/backbones/.'
            )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f'Missing checkpoint: {self.checkpoint_path}')

        # Preserve original model source without modifying its implementation.
        if str(self.model_dir) not in sys.path:
            sys.path.insert(0, str(self.model_dir))
        from mobilenet_v2_tsm import MobileNetV2

        if device == 'auto':
            device = ('mps' if torch.backends.mps.is_available()
                      else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.device = torch.device(device)

        self.model = MobileNetV2(n_class=2)
        ckpt = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        if not isinstance(ckpt, dict) or 'model' not in ckpt:
            raise ValueError("Expected checkpoint containing key 'model' (original training format)")
        self.model.load_state_dict(ckpt['model'], strict=True) # load model
        self.model = self.model.to(self.device).eval() # Để sang chế độ inference
        ####

        # Architectural temporal memory: NOT the 8-logit smoothing window.
        self.cache = [torch.zeros(1, *shape, device=self.device)
                      for shape in CACHE_SHAPES]
        self.logit_history: deque[torch.Tensor] = deque(maxlen=logit_avg_window)
        self.processed = 0
        self.last_output: ActionOutput | None = None

    def process(self, packet: FramePacket) -> ActionOutput:
        """
        Infer ONCE on the unflipped packet; caller handles scheduling.
        Đây là phương thức được main.py gọi mỗi lần FrameManager chọn một frame cho TSM.
        """
        tic = time.perf_counter()
        with torch.inference_mode():
            
            # Preprocessing
            x = preprocess_tsm(packet.bgr, self.device)

            # Model inference/Forward pass
            model_out = self.model(x, *self.cache)
            logits, *new_cache = model_out
            if len(new_cache) != len(CACHE_SHAPES):
                raise RuntimeError(f'Expected {len(CACHE_SHAPES)} cache outputs; '
                                   f'got {len(new_cache)}')
            self.cache = new_cache # Update cache for next inference

            # Detached to avoid retaining a graph, even if inference_mode changes.
            logits = logits.detach()
            self.processed += 1
            self.logit_history.append(logits)
            raw_probs = torch.softmax(logits, dim=1)[0]

            raw = tuple(float(v) for v in logits[0].cpu().tolist())
            raw_p = tuple(float(v) for v in raw_probs.cpu().tolist())
            ready = self.processed >= self.warmup_frames
            if ready:
                avg = torch.stack(list(self.logit_history)).mean(dim=0)
                probabilities = torch.softmax(avg, dim=1)[0]
                avg_vals = tuple(float(v) for v in avg[0].cpu().tolist())
                prob_vals = tuple(float(v) for v in probabilities.cpu().tolist())
                predicted = self.classes[int(probabilities.argmax().item())]
            else:
                avg_vals = None
                prob_vals = None
                predicted = None

        result = ActionOutput(
            frame_id=packet.frame_id,
            timestamp_s=packet.timestamp_s,
            inference_index=self.processed,
            raw_logits=raw,
            raw_probabilities=raw_p,
            averaged_logits=avg_vals,
            probabilities=prob_vals,
            predicted_class=predicted,
            ready=ready,
            inference_ms=(time.perf_counter() - tic) * 1000.0,
        )
        self.last_output = result
        return result

    def reset_temporal_state(self):
        """Explicit model-session reset; NOT called when the action label changes."""
        self.cache = [torch.zeros(1, *shape, device=self.device)
                      for shape in CACHE_SHAPES]
        self.logit_history.clear()
        self.processed = 0
        self.last_output = None
