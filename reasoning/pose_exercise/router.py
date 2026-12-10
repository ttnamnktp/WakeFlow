"""Route recognized exercises to pose counters and DTW evaluation."""

from functools import partial
from pathlib import Path

from core.signal_event import SignalEvent
from modules.pose.features import FeatureExtractor
from reasoning.pose_exercise.counter import (
    CounterOptions,
    EvaluatedCounter,
)
from reasoning.pose_exercise.evaluation import evaluate_attempt
from reasoning.pose_exercise.reference import load_reference_features


class ExerciseRouter:
    LABEL_MAP = {
        "squat": "squat",
        "push-up": "pushup",
        "pushup": "pushup",
        "push up": "pushup",
    }

    def __init__(
        self,
        *,
        model_path,
        references,
        fixed_exercise=None,
        action_topic="action.tsm",
        confidence_threshold=0.75,
        stable_predictions=3,
        action_max_age_s=1.0,
        pass_percent=75.0,
    ):
        self.fixed_exercise = fixed_exercise
        self.action_topic = action_topic
        self.confidence_threshold = float(confidence_threshold)
        self.stable_predictions = int(stable_predictions)
        self.action_max_age_s = float(action_max_age_s)

        if self.stable_predictions < 1:
            raise ValueError("stable_predictions must be positive")

        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Invalid classification confidence threshold")

        self.extractors = {}
        self.counters = {}

        project_root = Path(__file__).resolve().parents[2]

        def resolve_path(value):
            path = Path(value).expanduser()
            return path if path.is_absolute() else project_root / path

        pose_model_path = resolve_path(model_path)

        for exercise, specification in references.items():
            reference = load_reference_features(
                resolve_path(specification["path"]),
                model_path=pose_model_path,
                exercise=exercise,
                start_s=specification.get("start_s", 0.0),
                end_s=specification.get("end_s"),
            )

            self.extractors[exercise] = FeatureExtractor(
                exercise=exercise,
                smoothing=0.4,
                visibility=0.55,
            )

            self.counters[exercise] = EvaluatedCounter(
                exercise=exercise,
                reference_features=reference,
                evaluator=partial(evaluate_attempt, weights=specification.get("weights")),
                options=CounterOptions(
                    pass_percent=pass_percent,
                    sample_s=specification.get("sample_s", CounterOptions.sample_s),
                    pushup_min_range=specification.get("pushup_min_range"),
                ),
            )

        if fixed_exercise is not None:
            if fixed_exercise not in self.counters:
                raise ValueError("No reference for fixed_exercise")

        self.active_exercise = None
        self.candidate = None
        self.candidate_streak = 0
        self.last_prediction_at = None

    def _read_action(self, event):
        """Update routing evidence from a new classification event."""
        output = event.payload
        self.last_prediction_at = event.timestamp_s

        exercise = None

        # Kinetics emits only completed predictions. Legacy TSM can emit
        # warmup events and exposes confidence through its probabilities.
        if getattr(output, "ready", True):
            label = (output.predicted_class or "").strip().lower()
            confidence = getattr(output, "confidence", None)
            if confidence is None and output.probabilities is not None:
                confidence = max(output.probabilities, default=0.0)

            if confidence is not None and confidence >= self.confidence_threshold:
                exercise = self.LABEL_MAP.get(label)

        if exercise not in self.counters:
            self.candidate = None
            self.candidate_streak = 0
            return

        if exercise == self.candidate:
            self.candidate_streak += 1
        else:
            self.candidate = exercise
            self.candidate_streak = 1

    def reset_tracking(self):
        """Discard routing and any partial repetition at a video boundary."""
        self._select_exercise(None, force=True)
        self.candidate = None
        self.candidate_streak = 0
        self.last_prediction_at = None
        for counter in self.counters.values():
            counter.last_end = float("-inf")

    def _requested_exercise(self, timestamp_s):
        """Return a stable and fresh exercise prediction."""
        if self.fixed_exercise is not None:
            return self.fixed_exercise

        if self.last_prediction_at is None:
            return None

        if timestamp_s - self.last_prediction_at > self.action_max_age_s:
            self.candidate = None
            self.candidate_streak = 0
            return None

        if self.candidate_streak < self.stable_predictions:
            return None

        return self.candidate

    def _select_exercise(self, requested, *, force=False):
        """Keep the current exercise locked during an active repetition."""
        if self.active_exercise is not None:
            current = self.counters[self.active_exercise]

            if current.phase == "moving" and not force:
                return

        if requested == self.active_exercise:
            return

        previous = self.active_exercise

        if previous is not None:
            self.counters[previous].reset()
            self.extractors[previous].reset()

        self.active_exercise = requested

        if requested is not None:
            self.counters[requested].reset()
            self.extractors[requested].reset()

        print(f"[router] Exercise changed: {previous} -> {requested}")

    def process(self, context):
        packet = context.packet
        timestamp_s = packet.timestamp_s

        # Count only new classifier outputs, not cached predictions.
        for event in context.feature_events:
            if self.fixed_exercise is None and event.topic == self.action_topic:
                self._read_action(event)

        requested = self._requested_exercise(timestamp_s)
        self._select_exercise(requested)

        pose_event = next(
            (
                event
                for event in reversed(context.feature_events)
                if event.topic == "pose.observation"
            ),
            None,
        )

        exercise = self.active_exercise

        payload = {
            "exercise": exercise or "unknown",
            "phase": "waiting",
            "features": None,
            "count": 0,
            "completed_reps": 0,
            "attempts": 0,
            "last_evaluation": None,
            "tracking_issue": "Waiting for stable exercise recognition.",
        }

        if exercise is not None:
            extractor = self.extractors[exercise]
            counter = self.counters[exercise]

            features = None

            if pose_event is not None:
                features = extractor.extract(
                    pose_event.payload,
                    timestamp_s=timestamp_s,
                )

            previous_attempts = counter.attempts

            # Missing pose observations must reach the counter so that
            # tracking-loss timeouts can terminate an active attempt.
            counter.update(
                features,
                timestamp_s=timestamp_s,
            )

            if counter.attempts != previous_attempts:
                result = counter.last_evaluation
                print(
                    f"[evaluation] Exercise: {exercise} | "
                    f"Score: {result['percent']} | "
                    f"Accepted: {result['accepted']} | "
                    f"Completed cycles: {counter.completed_reps} | "
                    f"DTW accepted: {counter.count} | "
                    f"Reason: {result['reason']}"
                )

            payload.update(
                exercise=exercise,
                phase=counter.phase,
                features=features,
                count=counter.count,
                completed_reps=counter.completed_reps,
                attempts=counter.attempts,
                last_evaluation=counter.last_evaluation,
                tracking_issue=(
                    extractor.last_issue
                    if pose_event is not None
                    else "Pose observation unavailable."
                ),
            )

        payload["counts_by_exercise"] = {
            name: {
                "completed_reps": counter.completed_reps,
                "count": counter.count,
            }
            for name, counter in self.counters.items()
        }

        return [
            SignalEvent(
                topic="pose.exercise",
                frame_id=packet.frame_id,
                timestamp_s=timestamp_s,
                payload=payload,
            )
        ]
