"""Box selection and temporal ROI policies, independent of the detector implementation.

Input coordinates are pixel xyxy on the ORIGINAL frame. Crop operations do not
upscale or hallucinate body parts outside the captured image.

Policies:
  fixed    : union of selected detections over the ENTIRE 16-frame clip (offline only)
  dynamic  : one detected/last-known ROI per frame
  smoothed : causal EMA over target bbox coordinates, using no future detections

For dynamic and smoothed, detection tracking still occurs over the current
sampled sequence; offline previews should not be mistaken for full online tracking.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def clip(self, width: int, height: int) -> "Box":
        x1 = max(0.0, min(float(width), self.x1))
        y1 = max(0.0, min(float(height), self.y1))
        x2 = max(x1, min(float(width), self.x2))
        y2 = max(y1, min(float(height), self.y2))
        return Box(x1, y1, x2, y2, self.confidence)

    def grow(self, frac: float, width: int, height: int) -> "Box":
        if frac < 0:
            raise ValueError("Margin must be >= 0")
        delta_x, delta_y = (self.x2 - self.x1) * frac, (self.y2 - self.y1) * frac
        return Box(self.x1-delta_x, self.y1-delta_y, self.x2+delta_x,
                   self.y2+delta_y, self.confidence).clip(width, height)

    def as_ints(self, width: int, height: int) -> tuple[int, int, int, int]:
        a = self.clip(width, height)
        x1 = int(np.floor(a.x1)); y1 = int(np.floor(a.y1))
        x2 = int(np.ceil(a.x2)); y2 = int(np.ceil(a.y2))
        x1 = min(max(x1, 0), width-1); y1 = min(max(y1, 0), height-1)
        x2 = min(max(x2, x1+1), width); y2 = min(max(y2, y1+1), height)
        return x1, y1, x2, y2

    def as_dict(self):
        return {"x1": round(self.x1, 2), "y1": round(self.y1, 2),
                "x2": round(self.x2, 2), "y2": round(self.y2, 2),
                "confidence": round(self.confidence, 3)}


def iou(a: Box, b: Box) -> float:
    w = max(0.0, min(a.x2,b.x2)-max(a.x1,b.x1))
    h = max(0.0, min(a.y2,b.y2)-max(a.y1,b.y1))
    overlap = w*h
    return overlap / max(a.area+b.area-overlap, 1e-8)


def select_target_boxes(candidates: Sequence[Sequence[Box]], width: int, height: int,
                        max_center_jump: float = 0.35) -> list[Box | None]:
    """Largest person in first successful frame; subsequently nearest consistent track.

    If all remaining candidates are too far from previous target and don't
    overlap it, the target is treated as temporarily missing, NOT switched.
    The chosen target is only an approximate baseline, not a person identity ID.
    """
    previous: Box | None = None
    picked: list[Box | None] = []
    diagonal = hypot(width, height)
    for frame_candidates in candidates:
        valid = [b.clip(width,height) for b in frame_candidates if b.clip(width,height).area > 1]
        if not valid:
            picked.append(None)
            continue
        if previous is None:
            best = max(valid, key=lambda b: b.area)
        else:
            def rank(b: Box):
                distance = hypot(b.center[0]-previous.center[0], b.center[1]-previous.center[1])/diagonal
                return 2.0*iou(b, previous) - distance + 0.001*b.confidence
            best = max(valid,key=rank)
            distance = hypot(best.center[0]-previous.center[0],best.center[1]-previous.center[1])/diagonal
            if iou(best,previous)<0.02 and distance > max_center_jump:
                picked.append(None)
                continue
        previous = best
        picked.append(best)
    return picked


def union_boxes(boxes: Sequence[Box | None]) -> Box | None:
    visible = [b for b in boxes if b is not None]
    if not visible:
        return None
    return Box(min(b.x1 for b in visible), min(b.y1 for b in visible),
               max(b.x2 for b in visible), max(b.y2 for b in visible))


def ema_box(prev: Box, cur: Box, alpha: float) -> Box:
    return Box(*(alpha*y+(1-alpha)*x for x,y in zip(
        (prev.x1, prev.y1, prev.x2, prev.y2),
        (cur.x1, cur.y1, cur.x2, cur.y2))), confidence=cur.confidence)


def create_roi_sequences(selected: Sequence[Box | None], width: int, height: int,
                         margin: float = 0.10, alpha: float = 0.35) -> dict[str, list[Box]]:
    """Fixed union, dynamic and smoothed ROI; missing detections keep last ROI.

    Before first detection: full frame fallback. If no detection at all:
    all policies use full frame fallback and the caller reports that failure.
    """
    if not 0 < alpha <= 1:
        raise ValueError('alpha must satisfy 0 < alpha <= 1')
    if margin < 0:
        raise ValueError('margin must be >= 0')
    full = Box(0,0,width,height)
    base_fixed = union_boxes(selected)
    fixed = (base_fixed.grow(margin,width,height) if base_fixed else full)
    last: Box | None = None
    ema: Box | None = None
    dynamic = []
    smoothed = []
    for detected in selected:
        if detected is not None:
            last = detected
            ema = detected if ema is None else ema_box(ema,detected,alpha)
        dynamic.append(last.grow(margin,width,height) if last else full)
        smoothed.append(ema.grow(margin,width,height) if ema else full)
    return {"fixed": [fixed]*len(selected), "dynamic": dynamic, "smoothed": smoothed}


def crop_letterbox(frame_bgr: np.ndarray, bbox: Box, size: int=224,
                   pad_bgr: tuple[int,int,int]=(114,114,114)) -> np.ndarray:
    """Return RGB uint8 letterboxed 224x224, preserving subject aspect ratio.

    Padding is applied only after cropping the requested ROI. When the ROI
    extends beyond the source image, it has already been clipped at the border.
    """
    if size < 1:
        raise ValueError('size must be positive')
    h,w=frame_bgr.shape[:2]
    if min(h,w)<1:
        raise ValueError('Invalid frame')
    x1,y1,x2,y2 = bbox.as_ints(w,h)
    crop = frame_bgr[y1:y2,x1:x2]
    ch,cw = crop.shape[:2]
    ratio=min(size/cw,size/ch)
    out_w=max(1,min(size,round(cw*ratio)))
    out_h=max(1,min(size,round(ch*ratio)))
    resized=cv2.resize(crop,(out_w,out_h),interpolation=cv2.INTER_LINEAR)
    canvas=np.full((size,size,3),pad_bgr,dtype=np.uint8)
    left=(size-out_w)//2; top=(size-out_h)//2
    canvas[top:top+out_h,left:left+out_w]=resized
    return cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)


def draw_selected(frame_bgr: np.ndarray, selected: Box | None) -> np.ndarray:
    image=frame_bgr.copy()
    if selected is not None:
        h,w=image.shape[:2]
        x1,y1,x2,y2=selected.as_ints(w,h)
        cv2.rectangle(image,(x1,y1),(x2,y2),(0,220,0),2)
        cv2.putText(image,f'person {selected.confidence:.2f}',(x1,max(15,y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,220,0),1,cv2.LINE_AA)
    else:
        cv2.putText(image,'NO DETECTION',(10,24),cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,(0,0,255),2,cv2.LINE_AA)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
