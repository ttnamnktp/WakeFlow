"""
Define the frame packet object, containing:
- frame_id
- timestamp_s : the time when the frame is captured
- bgr: the contained image (content) of the frame

frozen=True - onced initialized, this object cannot be changed as this reflects 
the flow of the camera, which should not be changed!
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FramePacket:
    frame_id: int          # 0-based index within this video stream
    timestamp_s: float     # seconds since stream start; shared by all modules
    bgr: np.ndarray        # ORIGINAL BGR frame; never flip or resize in-place
