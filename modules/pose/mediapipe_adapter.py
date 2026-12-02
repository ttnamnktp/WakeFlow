"""MediaPipe Pose Landmarker adapter for the feature pipeline."""

from dataclasses import dataclass
from pathlib import Path

from modules.pose.features import FeatureExtractor
from reasoning.pose_exercise.counter import EvaluatedCounter
from reasoning.pose_exercise.counter import EvaluatedCounter
from reasoning.pose_exercise.evaluation import evaluate_attempt
from reasoning.pose_exercise.reference import load_reference_features


import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from core.data_types import FramePacket
from core.signal_event import SignalEvent


@dataclass(frozen=True)
class PosePoint:
    x: float
    y: float
    z: float
    visibility: float | None
    presence: float | None


@dataclass(frozen=True)
class PoseObservation:
    # First detected person, matching numPoses=1 in the JavaScript version.
    landmarks: tuple[PosePoint, ...]
    world_landmarks: tuple[PosePoint, ...]
    width: int
    height: int

    @property
    def detected(self) -> bool:
        return bool(self.landmarks)


def convert_points(points) -> tuple[PosePoint, ...]:
    return tuple(
        PosePoint(
            x=float(point.x),
            y=float(point.y),
            z=float(point.z),
            visibility=point.visibility,
            presence=point.presence,
        )
        for point in points
    )


class MediaPipePoseAdapter:
    def __init__(self, *, model_path: str):
        path = Path(model_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Missing MediaPipe pose model: {path}")

        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(path.resolve()),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)
        self.last_timestamp_ms = -1
        # self.extractor = FeatureExtractor(
        #     "squat",
        #     smoothing=0.4,
        #     visibility=0.55,
        # )
        # project_root = Path(__file__).resolve().parents[2]
        # reference_path = project_root / "assets/reference/squat_features.json"

        # reference_features = load_reference_features(
        #     project_root / "assets/reference/squat.mp4",
        #     model_path=project_root / "checkpoints/pose/pose_landmarker_full.task",
        #     exercise="squat",
        #     start_s=0.0,
        #     end_s=None,
        # )

        # self.counter = EvaluatedCounter(
        #     exercise="squat",
        #     reference_features=reference_features,
        #     evaluator=evaluate_attempt,
        # )

    def process(self, frame: FramePacket):
        # The pipeline timestamps are in seconds.
        # MediaPipe expects increasing integer timestamps in milliseconds.
        timestamp_ms = max(
            round(frame.timestamp_s * 1000),
            self.last_timestamp_ms + 1,
        )

        rgb = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb,
        )

        result = self.detector.detect_for_video(image, timestamp_ms)
        self.last_timestamp_ms = timestamp_ms

        landmarks = (
            convert_points(result.pose_landmarks[0])
            if result.pose_landmarks else ()
        )
        world_landmarks = (
            convert_points(result.pose_world_landmarks[0])
            if result.pose_world_landmarks else ()
        )

        height, width = frame.bgr.shape[:2]
        observation = PoseObservation(
            landmarks=landmarks,
            world_landmarks=world_landmarks,
            width=width,
            height=height,
        )

        # features = self.extractor.extract(
        #     observation,
        #     timestamp_s=frame.timestamp_s,
        # )

        # previous_attempts = self.counter.attempts

        # self.counter.update(
        #     features,
        #     timestamp_s=frame.timestamp_s,
        # )

        # if frame.frame_id % 30 == 0:
        #     print(self.counter.diagnostics(features))

        # if self.counter.attempts != previous_attempts:
        #     print(self.counter.last_evaluation)

        # return [
        #     SignalEvent(
        #         topic="pose.observation",
        #         frame_id=frame.frame_id,
        #         timestamp_s=frame.timestamp_s,
        #         payload=observation,
        #     ),
        #     SignalEvent(
        #         topic="pose.exercise",
        #         frame_id=frame.frame_id,
        #         timestamp_s=frame.timestamp_s,
        #         payload={
        #             "exercise": self.counter.exercise,
        #             "phase": self.counter.phase,
        #             "features": features,
        #             "count": self.counter.count,
        #             "completed_reps": self.counter.completed_reps,
        #             "attempts": self.counter.attempts,
        #             "last_evaluation": self.counter.last_evaluation,
        #             "tracking_issue": self.extractor.last_issue,
        #         },
        #     ),
        # ]
        return [
            SignalEvent(
                topic="pose.observation",
                frame_id=frame.frame_id,
                timestamp_s=frame.timestamp_s,
                payload=observation,
            )
        ]
    def close(self):
        self.detector.close()