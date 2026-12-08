"""Evaluate WakeFlow's pose rep counter on labeled MM-Fit video sets."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean

EXERCISES = {"squats": "squat", "pushups": "pushup"}


def read_sets(path, exercises, frame_base):
    with path.open(encoding="utf-8-sig", newline="") as file:
        for line, row in enumerate(csv.reader(file), 1):
            if not row or not any(cell.strip() for cell in row):
                continue
            start, end, reps, label = (cell.strip() for cell in row)
            if label not in exercises:
                continue
            start, end, reps = int(start), int(end), int(reps)
            if start < frame_base or end < start or reps < 0:
                raise ValueError(f"Invalid set on CSV line {line}: {row}")
            yield line, start, end, reps, EXERCISES[label]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("w01_evaluation.csv"))
    parser.add_argument("--exercise", choices=tuple(EXERCISES), action="append")
    parser.add_argument("--frame-base", type=int, choices=(0, 1), default=0,
                        help="Base of frame numbers in the annotation CSV")
    args = parser.parse_args()
    sets = list(read_sets(args.labels, args.exercise or EXERCISES, args.frame_base))
    if not sets:
        parser.error("No matching squat or push-up sets in the CSV.")
    for source in (args.video, args.labels, args.config):
        if not source.is_file():
            parser.error(f"Input file not found: {source}")
        if args.output.resolve() == source.resolve():
            parser.error("Output must be different from every input file.")

    import cv2
    import yaml
    from core.data_types import FramePacket
    from modules.pose.features import FeatureExtractor
    from modules.pose.mediapipe_adapter import MediaPipePoseAdapter
    from reasoning.pose_exercise.counter import CounterOptions, EvaluatedCounter
    from reasoning.pose_exercise.evaluation import evaluate_attempt
    from reasoning.pose_exercise.reference import load_reference_features

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = next(module["params"] for module in config["reasoning_pipeline"]["modules"]
                    if module["name"] == "exercise_router")
    project = Path(__file__).resolve().parent
    model = project / Path(settings["model_path"]).expanduser()
    references = {}
    for exercise in sorted({item[-1] for item in sets}):
        spec = settings["references"][exercise]
        references[exercise] = load_reference_features(
            project / Path(spec["path"]).expanduser(),
            model_path=model,
            exercise=exercise,
            start_s=spec.get("start_s", 0.0),
            end_s=spec.get("end_s"),
        )

    capture = cv2.VideoCapture(str(args.video))
    rows = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video reports an invalid FPS.")
        for line, start, end, truth, exercise in sets:
            first = start - args.frame_base
            last = end - args.frame_base
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"Cannot seek to frame {first} for CSV line {line}.")

            extractor = FeatureExtractor(exercise=exercise, smoothing=0.4, visibility=0.55)
            counter = EvaluatedCounter(
                exercise=exercise, reference_features=references[exercise],
                evaluator=evaluate_attempt,
                options=CounterOptions(pass_percent=settings.get("pass_percent", 75.0)),
            )
            detector = MediaPipePoseAdapter(model_path=str(model))
            valid_frames = 0
            try:
                for index in range(first, last + 1):
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot read frame {index} for CSV line {line}.")
                    timestamp = (index - first) / fps
                    packet = FramePacket(frame_id=index, timestamp_s=timestamp, bgr=bgr)
                    observation = detector.process(packet)[0].payload
                    features = extractor.extract(observation, timestamp_s=timestamp)
                    valid_frames += features is not None
                    counter.update(features, timestamp_s=timestamp)
            finally:
                detector.close()

            predicted = counter.completed_reps
            error = predicted - truth
            rows.append(dict(csv_line=line, exercise=exercise, start_frame=start,
                             end_frame=end, ground_truth=truth, completed_cycles=predicted,
                             dtw_accepted=counter.count, signed_error=error,
                             absolute_error=abs(error),
                             feature_coverage=round(valid_frames / (last - first + 1), 4)))
            print(f"Set {line} ({exercise}): detected {predicted}/{truth}, "
                  f"DTW accepted {counter.count}, error {error:+d}", flush=True)
    finally:
        capture.release()

    with args.output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Overall MAE: {mean(row['absolute_error'] for row in rows):.2f} reps/set")
    for exercise in references:
        errors = [row["absolute_error"] for row in rows if row["exercise"] == exercise]
        print(f"{exercise}: MAE {mean(errors):.2f} reps/set, "
              f"exact match {errors.count(0)}/{len(errors)}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
