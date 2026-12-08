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


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def find_squat_reps(frame_features, fps):
    """Return pairs of inclusive indices into frame_features."""
    import numpy as np
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks

    min_drop_deg = 25.0
    min_rep_s = 0.6
    max_rep_s = 5.0
    reps = []

    # Split at missing poses so one rep cannot span a tracking gap.
    valid = np.array([features is not None for features in frame_features])
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))

    for start, stop in edges.reshape(-1, 2):
        if stop - start < 3:
            continue

        knee = np.array([
            features[0] * 180.0
            for features in frame_features[start:stop]
        ])
        smooth = median_filter(knee, size=3, mode="nearest")
        peaks, _ = find_peaks(
            smooth,
            prominence=8.0,
            distance=max(1, round(0.35 * fps)),
        )

        for left, right in zip(peaks, peaks[1:]):
            duration = (right - left) / fps
            if not min_rep_s <= duration <= max_rep_s:
                continue

            bottom = smooth[left:right + 1].min()
            drop = min(smooth[left], smooth[right]) - bottom
            if drop >= min_drop_deg:
                reps.append((int(start + left), int(start + right)))

    return reps


def save_pushup_debug(cv2, bgr, observation, diagnostics, frame):
    """Save the right-arm overlay for the two frames selected in w01."""
    raw = diagnostics.get("raw_degrees")
    smooth = diagnostics.get("degrees")
    if raw is None or smooth is None:
        print(f"[pushup debug] frame={frame} pose unavailable", flush=True)
        return

    caption = (
        f"Frame {frame} | {diagnostics.get('sides', '-')} | "
        f"elbow raw {raw[0]:.1f} | smooth {smooth[0]:.1f}"
    )
    print(f"[pushup debug] {caption}", flush=True)
    landmarks = observation.landmarks
    if landmarks is None or len(landmarks) <= 16:
        print(f"[pushup debug] frame={frame} right-arm landmarks unavailable", flush=True)
        return

    joints = [landmarks[index] for index in (12, 14, 16)]
    if not all(math.isfinite(value) for joint in joints for value in (joint.x, joint.y)):
        print(f"[pushup debug] frame={frame} invalid right-arm coordinates", flush=True)
        return

    image = bgr.copy()
    height, width = image.shape[:2]
    points = [(round(joint.x * width), round(joint.y * height)) for joint in joints]
    color = (0, 200, 255)
    for first, second in zip(points, points[1:]):
        cv2.line(image, first, second, color, 3, cv2.LINE_AA)
    for (x, y), label in zip(points, ("shoulder", "elbow", "wrist")):
        cv2.circle(image, (x, y), 5, color, -1)
        cv2.putText(image, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)
    cv2.putText(image, caption, (12, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 2, cv2.LINE_AA)
    path = f"debug_pushup_{frame}.jpg"
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not save {path}")
    print(f"[pushup debug] saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path, default=Path("w01_evaluation.csv"))
    parser.add_argument("--exercise", choices=tuple(EXERCISES), action="append")
    parser.add_argument("--frame-base", type=int, choices=(0, 1), default=0,
                        help="Base of frame numbers in the annotation CSV")
    parser.add_argument("--set-line", type=int, help="Evaluate only this CSV line")
    parser.add_argument("--trace", type=Path, help="Write frame and attempt diagnostics")
    parser.add_argument("--manual-rep", type=int, nargs=2, metavar=("START", "END"),
                        help="Score one inclusive frame range directly, bypassing rep detection")
    args = parser.parse_args()
    if args.manual_rep and args.set_line is None:
        parser.error("--manual-rep requires --set-line.")
    if not args.labels.is_file():
        parser.error(f"Labels file not found: {args.labels}")
    sets = list(read_sets(args.labels, args.exercise or EXERCISES, args.frame_base))
    if args.set_line is not None:
        sets = [item for item in sets if item[0] == args.set_line]
    if not sets:
        parser.error("No matching squat or push-up sets in the CSV.")
    outputs = [args.output] if not args.manual_rep else []
    if args.trace:
        outputs.append(args.trace)
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("Output and trace must be distinct files.")
    for source in (args.video, args.labels, args.config):
        if not source.is_file():
            parser.error(f"Input file not found: {source}")
        if any(path.resolve() == source.resolve() for path in outputs):
            parser.error("Output must be different from every input file.")

    import cv2
    import yaml
    from core.data_types import FramePacket
    from modules.pose.features import FeatureExtractor, draw_squat_debug
    from modules.pose.mediapipe_adapter import MediaPipePoseAdapter
    from reasoning.pose_exercise.counter import CounterOptions, EvaluatedCounter, valid_feature
    from reasoning.pose_exercise.dtw import resample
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

        if exercise == "pushup":
            angles = [sample[0] * 180 for sample in resample(references[exercise], 32)]
            print(
                f"[pushup reference] elbow_min={min(angles):.1f} "
                f"elbow_max={max(angles):.1f} range={max(angles) - min(angles):.1f}",
                flush=True,
            )

    capture = cv2.VideoCapture(str(args.video))
    rows = []
    peak_dtw_rows = []
    trace = []
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {args.video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video reports an invalid FPS.")
        for line, start, end, truth, exercise in sets:
            manual_features = []
            frame_features = []
            if args.manual_rep:
                rep_start, rep_end = args.manual_rep
                if not start <= rep_start < rep_end <= end:
                    parser.error("--manual-rep must lie within the selected set.")
            first = start - args.frame_base
            last = end - args.frame_base
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"Cannot seek to frame {first} for CSV line {line}.")

            extractor = FeatureExtractor(exercise=exercise, smoothing=0.4, visibility=0.55)
            counter = EvaluatedCounter(
                exercise=exercise, reference_features=references[exercise],
                evaluator=evaluate_attempt,
                options=CounterOptions(
                    pass_percent=settings.get("pass_percent", 75.0),
                    cooldown_s=0.0,
                    sample_s=0.05,
                ),
            )
            detector = MediaPipePoseAdapter(model_path=str(model))
            valid_frames = 0
            rep_bottom_angle = math.inf
            rep_bottom_image = None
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
                    frame = index + args.frame_base
                    if exercise == "pushup" and line == 4 and frame in (12161, 12176):
                        save_pushup_debug(cv2, bgr, observation, extractor.diagnostics, frame)
                    valid = valid_feature(features)
                    if (
                        exercise == "squat" and line == 1 and 2170 <= frame <= 2218
                        and valid and features[0] < rep_bottom_angle
                    ):
                        rep_bottom_angle = features[0]
                        rep_bottom_image = draw_squat_debug(
                            bgr, observation, extractor.diagnostics,
                            f"MM-Fit frame {frame}",
                        )
                    frame_features.append(tuple(features) if valid else None)
                    if args.manual_rep and rep_start <= frame <= rep_end:
                        manual_features.append((frame, features if valid else None))

                    phase_before = counter.phase
                    attempt_before = counter.attempts
                    start_at = counter.buffer[0][1] if counter.buffer else None
                    if exercise != "squat" or args.trace:
                        counter.update(features, timestamp_s=timestamp)

                    if args.trace:
                        stats = counter.diagnostics(features)
                        result = counter.last_evaluation if counter.attempts != attempt_before else {}
                        first_sample_at = (counter.buffer[0][1] if counter.buffer else None)
                        if result:
                            first_sample_at = start_at
                        first_sample_frame = (start + round(first_sample_at * fps)
                                              if first_sample_at is not None else None)
                        trace.append(dict(
                            csv_line=line, exercise=exercise, frame=frame,
                            time_s=round(index / fps, 4), phase_before=phase_before,
                            phase_after=counter.phase, primary_angle_deg=stats["primary_angle_deg"],
                            starting_angle_deg=stats["starting_angle_deg"],
                            bend_below_deg=stats["bend_below_deg"],
                            return_above_deg=stats["return_above_deg"],
                            sample_count=len(result["sequence"]) if result else stats["samples"],
                            cooldown_active=timestamp - counter.last_end < counter.options.cooldown_s,
                            cycle_start_frame=first_sample_frame,
                            report_frame=frame if result else None, attempt=result.get("attempt"),
                            completed=result.get("completed"), accepted=result.get("accepted"),
                            dtw_percent=result.get("percent"), dtw_distance=result.get("distance"),
                            motion_coverage=result.get("coverage"), reason=result.get("reason"),
                        ))
                        if result:
                            print(f"  Attempt {result['attempt']} | frames {first_sample_frame}–{frame} "
                                  f"| score={result['percent']} | {result['reason']}")
            finally:
                detector.close()

            if rep_bottom_image is not None:
                image_path = "debug_w01_rep_bottom.jpg"
                if not cv2.imwrite(image_path, rep_bottom_image):
                    raise OSError(f"Could not save {image_path}")
                print(f"[video] Saved {image_path}", flush=True)

            if args.manual_rep:
                sequence = [features for _, features in manual_features if features is not None]
                if len(sequence) != len(manual_features):
                    print(f"Manual rep: {len(manual_features) - len(sequence)} invalid frames "
                          "were omitted before DTW.")
                if len(sequence) < 2:
                    parser.error("The manual segment has fewer than two valid pose samples.")
                score = evaluate_attempt(sequence, references[exercise])
                print(f"Manual rep {rep_start}–{rep_end}: {score['percent']:.1f}% "
                      f"(threshold {counter.options.pass_percent:g}%, "
                      f"DTW distance {score['distance']:.4f}, "
                      f"motion coverage {score['coverage']:.3f})")
                continue

            predicted = counter.completed_reps
            accepted = counter.count

            if exercise == "squat":
                reps = find_squat_reps(frame_features, fps)
                predicted = len(reps)
                accepted = 0

                for number, (left, right) in enumerate(reps, start=1):
                    sequence = frame_features[left:right + 1]
                    score = evaluate_attempt(
                        sequence,
                        references[exercise],
                        weights=(0.7, 0.2, 0.1),  # knee, hip, torso tilt
                    )
                    passed = score["percent"] >= counter.options.pass_percent
                    accepted += int(passed)

                    print(
                        f"[peak] Rep {number} | frames {start + left}–{start + right} "
                        f"| DTW {score['percent']:.1f}% | distance={score['distance']:.4f} "
                        f"| coverage={score['coverage']:.3f} | passed={passed}",
                        flush=True,
                    )
                    actual = resample(sequence, 32)
                    expected = resample(references[exercise], 32)
                    for sample, (rep_angles, ref_angles) in enumerate(zip(actual, expected)):
                        row = {
                            "csv_line": line, "rep": number,
                            "start_frame": start + left, "end_frame": start + right,
                            "dtw_percent": score["percent"], "dtw_distance": score["distance"],
                            "motion_coverage": score["coverage"], "passed": passed,
                            "progress_pct": round(100 * sample / (len(actual) - 1), 2),
                        }
                        for channel, actual_angle, reference_angle in zip(
                            ("knee", "hip", "torso_tilt"), rep_angles, ref_angles
                        ):
                            row[f"rep_{channel}_deg"] = actual_angle * 180
                            row[f"ref_{channel}_deg"] = reference_angle * 180
                        peak_dtw_rows.append(row)

            error = predicted - truth
            rows.append(dict(csv_line=line, exercise=exercise, start_frame=start,
                             end_frame=end, ground_truth=truth, completed_cycles=predicted,
                             dtw_accepted=accepted, signed_error=error,
                             absolute_error=abs(error),
                             feature_coverage=round(valid_frames / (last - first + 1), 4)))
            print(f"Set {line} ({exercise}): detected {predicted}/{truth}, "
                  f"DTW accepted {accepted}, error {error:+d}", flush=True)
    finally:
        capture.release()

    if args.trace:
        write_csv(args.trace, trace)
        print(f"Frame trace: {args.trace}")
    if args.manual_rep:
        return
    write_csv(args.output, rows)
    if peak_dtw_rows:
        dtw_path = args.output.with_name(f"{args.output.stem}_dtw.csv")
        write_csv(dtw_path, peak_dtw_rows)
        print(f"Peak DTW diagnostics: {dtw_path}")

    print(f"Overall MAE: {mean(row['absolute_error'] for row in rows):.2f} reps/set")
    for exercise in references:
        errors = [row["absolute_error"] for row in rows if row["exercise"] == exercise]
        print(f"{exercise}: MAE {mean(errors):.2f} reps/set, "
              f"exact match {errors.count(0)}/{len(errors)}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
