"""S1: isolate the largest detected person while keeping P0 center-crop geometry.

No ROI extraction, spatial re-centering, or temporal tracking. This makes the
background suppression effect independently testable against P0 center crop.
"""
from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from ..preprocess import raw_and_crop

OUTPUT_SIZE = 224
DEFAULT_BG_RGB = (114, 114, 114)


@dataclass(frozen=True)
class SegmentationResult:
    mask: np.ndarray | None                 # uint8 0/255, full original frame resolution
    box: tuple[float, float, float, float] | None
    confidence: float | None
    candidate_count: int
    fallback_reason: str | None


def select_largest_person(result, original_hw: tuple[int, int], dilate_px: int = 0) -> SegmentationResult:
    """Select class-0 PERSON with largest predicted BOX area (not mask area).

    Ultralytics ``retina_masks=True`` returns masks in source-image coordinates;
    nearest-neighbor resizing is a defensive fallback for version differences.
    """
    if dilate_px < 0:
        raise ValueError('dilate_px must be nonnegative')
    height, width = original_hw
    if height < 1 or width < 1:
        raise ValueError('Invalid original frame dimensions')
    boxes = getattr(result, 'boxes', None)
    masks = getattr(result, 'masks', None)
    if boxes is None or masks is None or getattr(masks, 'data', None) is None:
        return SegmentationResult(None, None, None, 0, 'no_person_mask')

    xyxy = boxes.xyxy.detach().cpu().numpy()
    cls = boxes.cls.detach().cpu().numpy()
    conf = boxes.conf.detach().cpu().numpy()
    raw_masks = masks.data.detach().cpu().numpy()
    if len(xyxy) != len(raw_masks):
        raise ValueError('YOLO segmentation box/mask count mismatch')

    candidates = []
    for i, (xy, klass) in enumerate(zip(xyxy, cls)):
        if int(klass) != 0:
            continue
        x1, y1, x2, y2 = [float(v) for v in xy]
        area = max(0.0, x2-x1)*max(0.0, y2-y1)
        if area > 0.0:
            candidates.append((area, i, (x1, y1, x2, y2)))
    if not candidates:
        return SegmentationResult(None, None, None, 0, 'no_person_mask')
    _, best_i, best_box = max(candidates, key=lambda x: x[0])
    mask = raw_masks[best_i]
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = (mask > 0.5).astype(np.uint8)*255
    if dilate_px:
        radius = int(dilate_px)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (radius*2+1, radius*2+1))
        mask = cv2.dilate(mask, kernel, iterations=1)
    if not np.any(mask):
        return SegmentationResult(None, best_box, float(conf[best_i]), len(candidates), 'empty_mask')
    return SegmentationResult(mask, best_box, float(conf[best_i]), len(candidates), None)


def crop_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Convert original-resolution mask to the EXACT P0 224x224 crop geometry.

    The mask is resized with nearest neighbor so its label values stay binary;
    P0 RGB frames still use their original bilinear resize implementation.
    """
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError('Expected uint8 single-channel binary mask')
    h, w = mask.shape
    scale = 256 / min(h, w)
    nw, nh = round(w * scale), round(h * scale)
    scaled = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    y, x = (nh - OUTPUT_SIZE)//2, (nw - OUTPUT_SIZE)//2
    return np.where(scaled[y:y+OUTPUT_SIZE, x:x+OUTPUT_SIZE] > 127, 255, 0).astype(np.uint8)


def apply_cropped_mask(frame_bgr: np.ndarray, mask_224: np.ndarray | None,
                       background_rgb: tuple[int,int,int] = DEFAULT_BG_RGB) -> np.ndarray:
    """Return 224x224 RGB uint8. None means keep original P0 for missed frames."""
    _, rgb_crop = raw_and_crop(frame_bgr)
    if mask_224 is None:
        return rgb_crop
    if mask_224.shape != (224, 224) or mask_224.dtype != np.uint8:
        raise ValueError(f'Expected (224,224) uint8 mask, got {mask_224.shape}/{mask_224.dtype}')
    out = rgb_crop.copy()
    out[mask_224 <= 127] = background_rgb
    return out


def mask_overlay(frame_bgr: np.ndarray, detection: SegmentationResult) -> np.ndarray:
    """RGB for diagnostic contact sheets, never used for training."""
    canvas = frame_bgr.copy()
    if detection.mask is not None:
        # Tint the selected foreground (BGR). Unselected people remain unhighlighted.
        selection = detection.mask > 127
        tint = np.array([30, 190, 30], dtype=np.float32)
        canvas[selection] = (canvas[selection].astype(np.float32)*.62 + tint*.38).astype(np.uint8)
        if detection.box is not None:
            x1,y1,x2,y2 = (int(round(v)) for v in detection.box)
            cv2.rectangle(canvas,(x1,y1),(x2,y2),(0,255,255),2)
    else:
        cv2.putText(canvas, 'NO PERSON MASK: P0 FALLBACK', (8,25),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 2)
    return cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)


class YOLOSegmentation:
    """Lazy import so E1-E4 can run without ultralytics installed."""
    def __init__(self, weights='yolo11s-seg.pt', device='cpu', conf=.15, imgsz=640,
                 batch_size=2, dilate_px=0):
        from ultralytics import YOLO
        if batch_size < 1 or imgsz < 1 or dilate_px < 0:
            raise ValueError('Invalid segmentation batch size, imgsz or dilation')
        self.model = YOLO(weights)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz
        self.batch_size = batch_size
        self.dilate_px = dilate_px

    def segment(self, frames: list[np.ndarray]) -> list[SegmentationResult]:
        selected = []
        for start in range(0, len(frames), self.batch_size):
            sub = frames[start:start+self.batch_size]
            results = self.model.predict(source=sub, classes=[0], conf=self.conf,
                                         imgsz=self.imgsz, retina_masks=True,
                                         device=self.device, verbose=False)
            if len(results) != len(sub):
                raise RuntimeError('YOLO returned wrong number of segmentation results')
            for frame, result in zip(sub, results):
                selected.append(select_largest_person(result, frame.shape[:2], self.dilate_px))
        return selected


# S2: P1 fixed-ROI geometry + per-frame person masking.
# Important: S1's mask cache is in P0 center-crop coordinates and CANNOT
# represent body parts outside that crop; S2 stores newly projected ROI masks.
def letterbox_binary_mask(full_mask: np.ndarray, bbox, size: int = OUTPUT_SIZE) -> np.ndarray:
    """Project full-frame mask into P1 crop_letterbox geometry, nearest neighbor.

    Cropping, rounding and offset match classify.roi.geometry.crop_letterbox.
    """
    if full_mask.ndim != 2 or full_mask.dtype != np.uint8:
        raise ValueError('Expected full-frame uint8 single-channel mask')
    if size < 1:
        raise ValueError('size must be positive')
    h, w = full_mask.shape
    x1, y1, x2, y2 = bbox.as_ints(w, h)
    clipped = full_mask[y1:y2, x1:x2]
    ch, cw = clipped.shape
    ratio = min(size / cw, size / ch)
    out_w = max(1, min(size, round(cw * ratio)))
    out_h = max(1, min(size, round(ch * ratio)))
    scaled = cv2.resize(clipped, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size), dtype=np.uint8)
    left, top = (size-out_w)//2, (size-out_h)//2
    canvas[top:top+out_h, left:left+out_w] = np.where(scaled > 127, 255, 0).astype(np.uint8)
    return canvas


def apply_roi_mask(frame_bgr: np.ndarray, bbox, mask_224: np.ndarray | None,
                   background_rgb: tuple[int, int, int] = DEFAULT_BG_RGB) -> np.ndarray:
    """S2 output RGB 224x224; absent mask falls back to original P1 crop.

    Outside the person becomes gray, including any P1 letterbox padding.
    """
    from ..roi.geometry import crop_letterbox
    rgb = crop_letterbox(frame_bgr, bbox)
    if mask_224 is None:
        return rgb
    if mask_224.shape != (224, 224) or mask_224.dtype != np.uint8:
        raise ValueError(f'Expected (224,224) uint8 mask, got {mask_224.shape}/{mask_224.dtype}')
    out = rgb.copy()
    out[mask_224 <= 127] = background_rgb
    return out
