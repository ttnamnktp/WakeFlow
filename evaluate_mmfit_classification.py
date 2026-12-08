"""Evaluate WakeFlow's Online TSM on labeled MM-Fit RGB video segments."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path


def normalize(label):
    label = label.strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    return {"squats": "squat", "pushups": "pushup"}.get(label, label)


@dataclass
class Segment:
    line: int
    start: int
    end: int
    label: str
    scheduled: int = 0
    votes: Counter = field(default_factory=Counter)


def read_segments(path, labels, frame_base):
    segments = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        for line, row in enumerate(csv.reader(file), 1):
            if not row or all(not cell.strip() for cell in row):
                continue
            if len(row) != 4:
                raise ValueError(f"{path}:{line}: expected start,end,reps,exercise")
            if line == 1 and row[0].strip().lower() in {"start", "start_frame"}:
                continue
            start, end = (int(cell) - frame_base for cell in row[:2])
            if not 0 <= start <= end:
                raise ValueError(f"{path}:{line}: invalid frame interval")
            label = normalize(row[3])
            if label in labels:
                segments.append(Segment(line, start, end, label))
    segments.sort(key=lambda segment: segment.start)
    if not segments:
        raise ValueError("No matching exercise segments in the labels CSV")
    if any(a.end >= b.start for a, b in zip(segments, segments[1:])):
        raise ValueError("Overlapping exercise segments")
    return segments


def evaluate(args):
    import cv2
    import yaml

    from core.data_types import FramePacket
    from core.module_registry import configured_modules

    with args.config.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    overrides = {"checkpoint": str(args.checkpoint)} if args.checkpoint else {}
    (runner,) = configured_modules(config, selected={"tsm"}, overrides={"tsm": overrides})
    labels = [normalize(label) for label in runner.module.recognizer.classes]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate exercise names after label normalization")
    segments = read_segments(args.labels, labels, args.label_frame_base)

    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {args.video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS is missing or invalid")

        frame_matrix = Counter()
        index = 0
        # Run continuously so cache and warmup match streaming inference.
        for frame_id in range(segments[-1].end + 1):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Video ended at frame {frame_id}, before the last labeled set")
            while frame_id > segments[index].end:
                index += 1
            segment = segments[index]
            timestamp = frame_id / fps
            if not runner.scheduler.should_run(timestamp):
                continue
            (event,) = runner.module.process(FramePacket(frame_id, timestamp, image))
            if frame_id < segment.start:
                continue
            segment.scheduled += 1
            result = event.payload
            if result.ready and result.predicted_class is not None:
                predicted = normalize(result.predicted_class)
                segment.votes[predicted] += 1
                frame_matrix[segment.label, predicted] += 1
    finally:
        cap.release()

    set_matrix = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["csv_line", "start_frame", "end_frame", "ground_truth",
                         "predicted", "correct", "scheduled", "scored", "votes"])
        for segment in segments:
            top = segment.votes.most_common(2)
            predicted = "__no_prediction__"
            if top:
                predicted = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else "__tie__"
            set_matrix[segment.label, predicted] += 1
            writer.writerow([segment.line, segment.start + args.label_frame_base,
                             segment.end + args.label_frame_base, segment.label,
                             predicted, int(predicted == segment.label), segment.scheduled,
                             sum(segment.votes.values()),
                             " ".join(f"{key}={value}" for key, value in sorted(segment.votes.items()))])

    print_metrics("Set-level", set_matrix, labels)
    print_metrics("Sampled-frame-level", frame_matrix, labels)
    scheduled = sum(segment.scheduled for segment in segments)
    print(f"Scored frames: {sum(frame_matrix.values())}/{scheduled} scheduled inside labeled sets")
    print(f"Per-set results: {args.out}")


def print_metrics(title, matrix, labels):
    total = sum(matrix.values())
    if not total:
        print(f"{title}: no predictions to score")
        return
    correct = sum(matrix[label, label] for label in labels)
    supported = [label for label in labels if any(actual == label for actual, _ in matrix)]
    f1 = []
    for label in supported:
        tp = matrix[label, label]
        actual_count = sum(count for (actual, _), count in matrix.items() if actual == label)
        predicted_count = sum(count for (_, pred), count in matrix.items() if pred == label)
        f1.append(2 * tp / (actual_count + predicted_count))
    print(f"{title}: accuracy={correct / total:.2%} ({correct}/{total})"
          f" | macro-F1={sum(f1) / len(f1):.4f}")
    columns = labels + sorted({p for _, p in matrix if p not in labels})
    print("actual / predicted | " + " | ".join(columns))
    for label in labels:
        print(label + " | " + " | ".join(str(matrix[label, pred]) for pred in columns))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label-frame-base", type=int, choices=(0, 1), default=0)
    parser.add_argument("--out", type=Path, default=Path("w01_classification_sets.csv"))
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
