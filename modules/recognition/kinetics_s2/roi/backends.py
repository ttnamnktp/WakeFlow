"""Pose / detection backends for offline person ROI comparison.

This file has no hard dependency on mediapipe or ultralytics at import time.
Each backend is instantiated and released separately to limit RAM use.
Coordinates, candidate IDs and keypoints are defined on *original BGR frames*.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve

import cv2
import numpy as np

from .geometry import Box

# Published model asset for MediaPipe's new Tasks API (not legacy mp.solutions).
MEDIAPIPE_LITE_URL = (
    'https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
    'pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
)


@dataclass
class PersonCandidate:
    box: Box
    # Pixel-coordinate (x,y) coordinates; None means no reliable keypoint.
    keypoints: list[tuple[float, float] | None] | None = None


# COCO-17 skeletal edges for Ultralytics YOLO pose.
COCO_EDGES = [(5,7),(7,9),(6,8),(8,10),(5,6),(5,11),(6,12),
              (11,12),(11,13),(13,15),(12,14),(14,16),(0,1),(0,2),
              (1,3),(2,4)]
# MediaPipe Pose 33-landmark body subset; hand/face connections deliberately sparse.
MP_EDGES = [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),
            (23,24),(23,25),(25,27),(24,26),(26,28),
            (15,17),(15,19),(16,18),(16,20),(27,29),(29,31),(28,30),(30,32)]


def box_from_landmarks(points: list[tuple[float,float] | None], width: int, height: int,
                       min_points: int = 6) -> Box | None:
    """Derive a person box from reliable landmarks, no hallucination outside frame.

    We require at least one visible shoulder and hip (to avoid accidental
    face-only detections) plus min_points. Bbox is clipped to original image.
    It remains a noisy estimate: limbs may extend past landmarks, so cropping
    still needs external margin.
    """
    reliable = [p for p in points if p is not None and np.isfinite(p).all()]
    if len(reliable) < min_points:
        return None
    if len(points) >= 25:
        if not any(points[i] is not None for i in (11,12)):
            return None
        if not any(points[i] is not None for i in (23,24)):
            return None
    xs, ys = zip(*reliable)
    box = Box(max(0.0, min(xs)), max(0.0, min(ys)),
              min(float(width), max(xs)), min(float(height), max(ys)), 1.0)
    if box.area <= 1:
        return None
    return box


def is_plausible_box(box: Box, width: int, height: int,
                     min_area_ratio: float = .035, min_side_ratio: float = .08) -> bool:
    """Coarse geometry gate to reject obviously tiny detections.

    Does NOT reject horizontally elongated boxes (push-ups). A plausible
    box is not necessarily the correct person; inspect visualization.
    """
    b = box.clip(width,height)
    return (b.area/(width*height) >= min_area_ratio
            and (b.x2-b.x1)/width >= min_side_ratio
            and (b.y2-b.y1)/height >= min_side_ratio)


class YOLOBackend:
    def __init__(self, weights: str, device: str='cpu', imgsz: int=640,
                 confidence: float=.15, batch: int=2, with_pose: bool=False,
                 keypoint_confidence: float=.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.name = 'yolo11s_pose' if with_pose else 'yolo11s_detect'
        self.weights=weights; self.device=device; self.imgsz=imgsz
        self.confidence=confidence; self.batch=batch
        self.with_pose=with_pose; self.kp_conf=keypoint_confidence
        self.edges=COCO_EDGES if with_pose else []

    def detect(self, frames: list[np.ndarray], indices: list[int], fps: float):
        output=[]
        for start in range(0,len(frames),self.batch):
            results=self.model.predict(source=frames[start:start+self.batch],
                                       classes=[0], conf=self.confidence,
                                       imgsz=self.imgsz,device=self.device,verbose=False)
            for result in results:
                current=[]
                if result.boxes is None:
                    output.append(current)
                    continue
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                confidence = result.boxes.conf.detach().cpu().numpy()
                keypoints = result.keypoints if self.with_pose else None
                kp_xy = keypoints.xy.detach().cpu().numpy() if keypoints is not None else None
                kp_conf = (keypoints.conf.detach().cpu().numpy()
                           if keypoints is not None and keypoints.conf is not None else None)
                for i,(coords,score) in enumerate(zip(xyxy,confidence)):
                    pts=None
                    if kp_xy is not None and i < len(kp_xy):
                        pts=[]
                        for k,xy in enumerate(kp_xy[i]):
                            prob=float(kp_conf[i,k]) if kp_conf is not None else 1.0
                            pts.append((float(xy[0]),float(xy[1]))
                                       if prob >= self.kp_conf and np.isfinite(xy).all() else None)
                    current.append(PersonCandidate(Box(*(float(v) for v in coords),float(score)),pts))
                output.append(current)
        if len(output) != len(frames):
            raise RuntimeError('YOLO produced a different number of outputs than frames')
        return output

    def close(self):
        del self.model


class MediaPipeBackend:
    def __init__(self, model_asset: Path, num_poses: int=1,
                 landmark_visibility: float=.35, min_points: int=6):
        try:
            import mediapipe as mp
        except ImportError as e:
            raise RuntimeError('Install MediaPipe Tasks: python -m pip install mediapipe') from e
        path = Path(model_asset).expanduser()
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            print('Downloading MediaPipe Pose Landmarker (lite) model from Google...',flush=True)
            temp=path.with_suffix('.partial')
            try:
                urlretrieve(MEDIAPIPE_LITE_URL,str(temp))
                if temp.stat().st_size < 1000:
                    raise RuntimeError('Downloaded pose asset is unexpectedly small')
                temp.replace(path)
            except Exception as e:
                temp.unlink(missing_ok=True)
                raise RuntimeError('Cannot download MediaPipe model; download manually from\n'
                                   f'{MEDIAPIPE_LITE_URL}\nto {path}') from e
        self.mp=mp
        options=mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=num_poses,
        )
        self.landmarker=mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self.name='mediapipe_pose'
        self.visibility=landmark_visibility
        self.min_points=min_points
        self.edges=MP_EDGES

    def detect(self, frames: list[np.ndarray], indices: list[int], fps: float):
        output=[]
        last_ts=-1
        for frame,frame_index in zip(frames,indices):
            h,w=frame.shape[:2]
            rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            # Contiguous SRGB is required by MediaPipe's Image constructor.
            image=self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                data=np.ascontiguousarray(rgb))
            ts=max(last_ts+1,round(frame_index/fps*1000))
            last_ts=ts
            result=self.landmarker.detect_for_video(image,ts)
            current=[]
            for pose in result.pose_landmarks:
                pts=[]
                for pt in pose:
                    visibility=float(getattr(pt,'visibility',1.0))
                    presence=float(getattr(pt,'presence',1.0))
                    if (visibility >= self.visibility and presence >= self.visibility
                            and np.isfinite(pt.x) and np.isfinite(pt.y)
                            and -.05 <= pt.x <= 1.05 and -.05 <= pt.y <= 1.05):
                        pts.append((float(np.clip(pt.x,0,1)*w),
                                    float(np.clip(pt.y,0,1)*h)))
                    else:
                        pts.append(None)
                box=box_from_landmarks(pts,w,h,self.min_points)
                if box is not None:
                    current.append(PersonCandidate(box,pts))
            output.append(current)
        return output

    def close(self):
        self.landmarker.close()


def backend_factory(name: str, args):
    if name=='mediapipe':
        return MediaPipeBackend(args.mediapipe_model,num_poses=args.num_poses,
                                landmark_visibility=args.landmark_visibility)
    if name=='yolo11s':
        return YOLOBackend('yolo11s.pt',args.detector_device,args.imgsz,
                           args.det_conf,args.det_batch,with_pose=False)
    if name=='yolo11s-pose':
        return YOLOBackend('yolo11s-pose.pt',args.detector_device,args.imgsz,
                           args.det_conf,args.det_batch,with_pose=True,
                           keypoint_confidence=args.landmark_visibility)
    if name=='yolo11n':
        return YOLOBackend('yolo11n.pt',args.detector_device,args.imgsz,
                           args.det_conf,args.det_batch,with_pose=False)
    raise ValueError(f'Unsupported backend: {name}')
