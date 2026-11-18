"""
VideoSource
- Own the ONE cv2.VideoCapture instance used by the entire app.


"""
import time
from pathlib import Path
from typing import Union

import cv2

from core.data_types import FramePacket


class VideoSource:
    def __init__(self, source: Union[int, str, Path]):
        self.is_camera = isinstance(source, int)
        
        if self.is_camera:
            # macOS backend used by the original Farneback experiment.
            # source/input is camera
            self.cap = cv2.VideoCapture(source, cv2.CAP_AVFOUNDATION)
        else:
            # source/input is video, used for testing
            self.cap = cv2.VideoCapture(str(source))
        if not self.cap.isOpened():
            raise RuntimeError(f'Cannot open video source: {source}')

        # Initialize frame_id, timestamp
        self.frame_id = 0
        self.start_perf = time.perf_counter()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))

        if not self.is_camera and not (0 < self.fps < 1000):
            self.cap.release()
            raise RuntimeError('Video file has unknown FPS; provide a constant-FPS video for Stage 1')

    def read(self):
        """
        Read a frame, return a frame packet object
        """
        ok, frame = self.cap.read()
        if not ok:
            return None

        if self.is_camera:
            timestamp_s = time.perf_counter() - self.start_perf
        else:
            # Deterministic replay for constant-FPS files. VFR support comes later.
            timestamp_s = self.frame_id / self.fps

        # create packet and update frame_id 
        packet = FramePacket(
            frame_id=self.frame_id,
            timestamp_s=float(timestamp_s),
            bgr=frame,
        )
        self.frame_id += 1
        return packet

    """
    These methods allow Video source run in "with" block
    """
    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
