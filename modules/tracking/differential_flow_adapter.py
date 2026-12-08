
"""Layer 2: Six differential motion maps, inspired by Runia et al. (2019)."""

from dataclasses import dataclass

import cv2
import numpy as np

from core.signal_event import SignalEvent


@dataclass(frozen=True)
class DifferentialFlowOutput:
    maps: np.ndarray  # (6, H, W)


class DifferentialFlowAdapter:
    def __init__(
        self,
        flow_width=96,
        flow_height=72,
        map_width=16,
        map_height=12,
        gaussian_sigma=2.0,
    ):
        self.flow_size = (int(flow_width), int(flow_height))
        self.map_size = (int(map_width), int(map_height))
        self.sigma = float(gaussian_sigma)
        self.prev_gray = None

    def process(self, frame):
        # 1. Current frame -> grayscale
        bgr = cv2.resize(
            frame.bgr,
            self.flow_size,
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        if self.prev_gray is None:
            self.prev_gray = gray
            return []

        # 2. Dense optical flow
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray,
            gray,
            None,
            0.5, 3, 15, 3, 5, 1.2, 0,
        )
        self.prev_gray = gray

        # 3. Gaussian spatial smoothing
        u = cv2.GaussianBlur(
            flow[..., 0], (0, 0), self.sigma
        )
        v = cv2.GaussianBlur(
            flow[..., 1], (0, 0), self.sigma
        )

        # 4. Spatial derivatives
        # Sobel after Gaussian blur approximates Gaussian derivatives.
        du_dx = cv2.Sobel(
            u, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8
        )
        du_dy = cv2.Sobel(
            u, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8
        )
        dv_dx = cv2.Sobel(
            v, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8
        )
        dv_dy = cv2.Sobel(
            v, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8
        )

        # 5. Six Runia motion representations
        raw_maps = (
            u,
            v,
            du_dx,
            dv_dy,
            du_dx + dv_dy,    # divergence
            dv_dx - du_dy,    # curl
        )

        # 6. Spatial downsampling for faster temporal filtering
        maps = np.stack([
            cv2.resize(
                m, self.map_size,
                interpolation=cv2.INTER_AREA,
            )
            for m in raw_maps
        ]).astype(np.float32)

        # Shape: (6, map_height, map_width)
        return [
            SignalEvent(
                topic="flow.differential",
                frame_id=frame.frame_id,
                timestamp_s=frame.timestamp_s,
                payload=DifferentialFlowOutput(maps=maps),
            )
        ]
