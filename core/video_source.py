"""
VideoSource
- Own the ONE cv2.VideoCapture instance used by the entire app.


"""
import time
import sys
from pathlib import Path
from typing import Union

import cv2

from core.data_types import FramePacket


class VideoSourceError(RuntimeError):
    pass


class VideoSource:
    def __init__(self, source: Union[int, str, Path]):
        self.is_camera = isinstance(source, int)
        self.source = source
        
        if self.is_camera:
            backend = cv2.CAP_AVFOUNDATION if sys.platform == 'darwin' else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(source, backend)
        else:
            # source/input is video, used for testing
            self.cap = cv2.VideoCapture(str(source))
        if not self.cap.isOpened():
            self.cap.release()
            if self.is_camera:
                raise self._camera_error('could not be opened')
            raise VideoSourceError(f'Cannot open video file: {source}')

        # Initialize frame_id, timestamp
        self.frame_id = 0
        self.start_perf = time.perf_counter()
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))

        if not self.is_camera and not (0 < self.fps < 1000):
            self.cap.release()
            raise VideoSourceError('Video file has unknown FPS; provide a constant-FPS video for Stage 1')

    def _camera_error(self, detail):
        hint = 'Check camera permissions and close other apps using the camera.'
        if sys.platform == 'darwin':
            hint += ' On macOS, check System Settings > Privacy & Security > Camera.'
        return VideoSourceError(f'Camera {self.source} {detail}. {hint}')

    def read(self):
        """
        Read a frame, return a frame packet object
        """
        # Give a newly opened camera time to deliver its first frame.
        deadline = time.monotonic() + 2.0 if self.is_camera and self.frame_id == 0 else None
        while True:
            ok, frame = self.cap.read()
            if ok and frame is not None and frame.size:
                break
            if not self.is_camera:
                if self.frame_id == 0:
                    raise VideoSourceError(f'Cannot decode the first frame of video file: {self.source}')
                return None
            if deadline is None:
                raise self._camera_error('stopped delivering frames')
            if time.monotonic() >= deadline:
                raise self._camera_error('did not deliver a first frame')
            time.sleep(0.05)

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
