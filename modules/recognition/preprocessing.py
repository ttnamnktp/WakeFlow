"""

Input preprocessing copied from the user's standalone Online TSM demo.

Only this file transforms the original FramePacket.bgr for recognition.
No horizontal flip is performed.

"""
from __future__ import annotations

import cv2
import numpy as np
import torch

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_tsm(frame_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    """BGR -> RGB -> shorter-side=256 -> center crop 224 -> normalize -> BCHW.

    This order (including round() and NumPy float32 arithmetic) intentionally
    matches the original standalone implementation. Input frame is not mutated.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = 256 / min(h, w)
    nw = round(w * scale)
    nh = round(h * scale)
    rgb = cv2.resize(rgb, (nw, nh))

    x = (nw - 224) // 2
    y = (nh - 224) // 2
    rgb = rgb[y:y + 224, x:x + 224]
    rgb = rgb.astype(np.float32) / 255.0
    rgb = (rgb - MEAN) / STD

    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy()).unsqueeze(0)
    return tensor.to(device)
