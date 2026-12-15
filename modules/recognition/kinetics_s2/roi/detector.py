"""Optional YOLO11n person detector. Imported only when roi-preview is used."""
from __future__ import annotations

import numpy as np
from .geometry import Box


class YOLOPersonDetector:
    def __init__(self, weights: str = 'yolo11n.pt', device: str = 'cpu',
                 confidence: float = 0.25, imgsz: int = 640, batch_size: int = 4):
        if not (0 <= confidence <= 1):
            raise ValueError('confidence must be between 0 and 1')
        try:
            from ultralytics import YOLO
        except ImportError as error:
            raise RuntimeError('Person detection needs ultralytics: python -m pip install ultralytics') from error
        self.model = YOLO(weights)
        self.device = device
        self.confidence = confidence
        self.imgsz = imgsz
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        self.batch_size = batch_size

    def detect(self, frames_bgr: list[np.ndarray]) -> list[list[Box]]:
        """Pass BGR numpy frames. COCO class id 0 is `person` for YOLO11n."""
        if not frames_bgr:
            return []
        output = []
        for start in range(0, len(frames_bgr), self.batch_size):
            result = self.model.predict(source=frames_bgr[start:start+self.batch_size],
                                        classes=[0], conf=self.confidence,
                                        imgsz=self.imgsz, device=self.device,
                                        verbose=False)
            for r in result:
                if r.boxes is None or len(r.boxes)==0:
                    output.append([])
                    continue
                coords = r.boxes.xyxy.detach().cpu().numpy()
                confs = r.boxes.conf.detach().cpu().numpy()
                output.append([Box(float(x1),float(y1),float(x2),float(y2),float(p))
                              for (x1,y1,x2,y2),p in zip(coords,confs)])
        if len(output) != len(frames_bgr):
            raise RuntimeError('Detector output length does not match input frames')
        return output
