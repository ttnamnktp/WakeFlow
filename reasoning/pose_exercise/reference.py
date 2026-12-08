"""Extract pose features from a reference video and select one complete rep."""

import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from modules.pose.features import FeatureExtractor
from .dtw import distance, motion_range, valid_feature


def select_reference_cycle(frames, times):
    """Select the first complete extended -> bent -> extended cycle."""
    if len(frames) != len(times) or len(frames) < 8:
        raise ValueError("The reference video has too few valid samples.")

    if not all(valid_feature(frame) for frame in frames):
        raise ValueError("The reference contains invalid feature samples.")

    # Estimate the extended posture using the 95th percentile.
    primary_angles = sorted(frame[0] for frame in frames)
    extended = primary_angles[
        math.floor((len(primary_angles) - 1) * 0.95)
    ]

    start = -1
    bent = False
    streak = 0

    for index, features in enumerate(frames):
        is_extended = abs(features[0] - extended) <= 0.05

        # Wait for two consecutive samples in the extended posture.
        if start < 0:
            streak = streak + 1 if is_extended else 0

            if streak >= 2:
                start = index - 1
                streak = 0

            continue

        # Wait for a sufficient decrease in the primary joint angle.
        if not bent:
            if extended - features[0] >= 0.12:
                bent = True
            elif is_extended:
                start = max(0, index - 1)

            continue

        # After bending, wait for two consecutive extended samples.
        streak = streak + 1 if is_extended else 0

        if streak >= 2:
            sequence = frames[start:index + 1]
            duration_ms = math.floor(
                (times[index] - times[start]) * 1000 + 0.5
            )

            if (
                800 <= duration_ms <= 8000
                and motion_range(sequence) >= 0.20
                and distance(sequence[0], sequence[-1]) <= 0.12
            ):
                print(
                    f"[reference] Selected one complete rep: "
                    f"{times[start]:.2f}s -> {times[index]:.2f}s, "
                    f"{len(sequence)} samples"
                )
                return tuple(sequence)

            # Continue searching if this cycle fails validation.
            start = index - 1
            bent = False
            streak = 0

        if times[index] - times[start] > 8.0:
            start = -1
            bent = False
            streak = 0

    raise ValueError(
        "No complete reference cycle found. "
        "The video must contain an extended -> bent -> extended cycle "
        "lasting 0.8-8 seconds with sufficient movement range."
    )


def load_reference_features(
    video_path,
    *,
    model_path,
    exercise="squat",
    start_s=0.0,
    end_s=None,
):
    """
    Extract normalized pose features and select one complete reference rep.

    Times are expressed in seconds.
    If end_s is None, processing continues until the video ends.
    Video timestamps are computed assuming a constant frame rate.
    """
    video_path = Path(video_path).expanduser()
    model_path = Path(model_path).expanduser()

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Reference video not found: {video_path.resolve()}"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Pose model not found: {model_path.resolve()}"
        )

    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("start_s must be finite and nonnegative.")

    if end_s is not None and (
        not math.isfinite(end_s) or end_s <= start_s
    ):
        raise ValueError("end_s must be finite and greater than start_s.")

    # Use the same feature extraction settings as the live camera pipeline.
    extractor = FeatureExtractor(
        exercise,
        smoothing=0.4,
        visibility=0.55,
    )

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(model_path.resolve()),
            delegate=python.BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    if exercise == "squat":
        from modules.pose.features import draw_squat_debug

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Unable to open reference video: {video_path}"
        )

    features_sequence = []
    sample_times = []
    last_sample_s = None
    last_valid_s = start_s
    last_timestamp_ms = -1
    decoded_frames = 0
    ref_bottom_angle = math.inf
    ref_bottom_image = None

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(
                "Unable to determine the reference video's frame rate."
            )

        with vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                timestamp_s = decoded_frames / fps
                decoded_frames += 1

                if timestamp_s < start_s:
                    continue

                if end_s is not None and timestamp_s >= end_s:
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb,
                )

                # MediaPipe requires increasing timestamps in milliseconds.
                timestamp_ms = max(
                    round(timestamp_s * 1000),
                    last_timestamp_ms + 1,
                )
                result = detector.detect_for_video(image, timestamp_ms)
                last_timestamp_ms = timestamp_ms

                observation = SimpleNamespace(
                    landmarks=(
                        result.pose_landmarks[0]
                        if result.pose_landmarks else ()
                    ),
                    world_landmarks=(
                        result.pose_world_landmarks[0]
                        if result.pose_world_landmarks else ()
                    ),
                )

                features = extractor.extract(
                    observation,
                    timestamp_s=timestamp_s,
                )

                if features is None:
                    if timestamp_s - last_valid_s > 0.35:
                        raise ValueError(
                            f"Reference tracking lost near "
                            f"{timestamp_s:.2f}s. "
                            f"{extractor.last_issue}"
                        )
                    continue

                last_valid_s = timestamp_s

                if exercise == "squat" and features[0] < ref_bottom_angle:
                    ref_bottom_angle = features[0]
                    ref_bottom_image = draw_squat_debug(
                        frame, observation, extractor.diagnostics,
                        f"Reference frame {decoded_frames - 1} ({timestamp_s:.2f}s)",
                    )

                # Match the live counter's default sampling interval.
                if (
                    last_sample_s is None
                    or timestamp_s - last_sample_s >= 0.1
                ):
                    features_sequence.append(tuple(features))
                    sample_times.append(timestamp_s)
                    last_sample_s = timestamp_s

    finally:
        capture.release()

    if len(features_sequence) < 8:
        raise ValueError(
            "The reference video contains too few valid samples. "
            "Check the selected interval and full-body visibility."
        )

    print(
        f"[reference] Extracted {len(features_sequence)} valid samples "
        f"from {video_path.name}"
    )

    reference = select_reference_cycle(features_sequence, sample_times)
    if ref_bottom_image is not None:
        debug_path = "debug_reference_bottom.jpg"
        if not cv2.imwrite(debug_path, ref_bottom_image):
            raise OSError(f"Could not save {debug_path}")
        print(f"[reference] Saved {debug_path}")

    return reference
