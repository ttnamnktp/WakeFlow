"""The ONLY image preprocessing implementation (dataset, video, webcam, preview)."""
from __future__ import annotations
import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def raw_and_crop(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """BGR -> RGB, shorter side 256, center crop 224 (original round policy)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if min(h, w) <= 0:
        raise ValueError("Empty frame")
    scale = 256 / min(h, w)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(rgb, (nw, nh))
    y, x = (nh - 224) // 2, (nw - 224) // 2
    return rgb, resized[y:y + 224, x:x + 224]


def normalize_rgb(rgb_uint8: np.ndarray) -> torch.Tensor:
    """Normalize an already-cropped RGB image to CHW float32."""
    if rgb_uint8.ndim != 3 or rgb_uint8.shape != (224, 224, 3):
        raise ValueError(f"Expected RGB image (224,224,3), got {rgb_uint8.shape}")
    arr = rgb_uint8.astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def preprocess_bgr(frame_bgr: np.ndarray) -> torch.Tensor:
    """Return CHW float32, shape [3,224,224]. No horizontal flip."""
    _, crop = raw_and_crop(frame_bgr)
    return normalize_rgb(crop)


def denormalize(chw: torch.Tensor) -> np.ndarray:
    """RGB image in [0,1] for visualization only."""
    value = chw.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(value * STD + MEAN, 0.0, 1.0)
