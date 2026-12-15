from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.signal_event import SignalEvent
from modules.recognition.kinetics_s2.adapter import KineticsS2Output
from reasoning.pose_exercise.router import ExerciseRouter


class ExerciseRouterTests(unittest.TestCase):
    def test_kinetics_routes_pose_to_dtw_and_idle_releases_exercise(self):
        sequence = [(angle,) * 3 for angle in (0.9, 0.8, 0.6, 0.4, 0.6, 0.8, 0.9)]
        with patch("reasoning.pose_exercise.router.load_reference_features",
                   return_value=sequence):
            router = ExerciseRouter(
                model_path="pose.task",
                references={exercise: {"path": exercise + ".mp4"}
                            for exercise in ("squat", "pushup")},
                action_topic="action.kinetics_s2",
                stable_predictions=2,
            )

        def step(frame_id, *, label=None, pose=None, topic="action.kinetics_s2"):
            timestamp_s = frame_id * 0.2
            events = []
            if label is not None:
                classes = ("Squat", "Push-up", "Idle")
                output = KineticsS2Output(
                    predicted_class=label, confidence=0.9,
                    probabilities=tuple(0.9 if name == label else 0.05 for name in classes),
                    classes=classes, mean_logits=(0.0, 0.0, 0.0),
                    window_start_s=0.0, window_end_s=timestamp_s,
                    roi_fallback=None, segmentation_fallback_frames=0, inference_ms=1.0,
                )
                events.append(SignalEvent(topic, frame_id, timestamp_s, output))
            if pose is not None:
                events.append(SignalEvent("pose.observation", frame_id, timestamp_s, pose))
            context = SimpleNamespace(
                packet=SimpleNamespace(frame_id=frame_id, timestamp_s=timestamp_s),
                feature_events=events,
            )
            return router.process(context)[0].payload

        self.assertEqual(step(0, label="Squat")["exercise"], "unknown")
        self.assertEqual(step(1, label="Squat", topic="action.tsm")["exercise"], "unknown")
        with patch.object(router.extractors["squat"], "extract", side_effect=sequence):
            self.assertEqual(step(2, label="Squat", pose=True)["exercise"], "squat")
            for frame_id in range(3, 9):
                result = step(frame_id, label="Idle" if frame_id == 6 else "Squat",
                              pose=True)
                self.assertEqual(result["exercise"], "squat")

        self.assertEqual(result["count"], 1)
        self.assertTrue(result["last_evaluation"]["accepted"])
        self.assertEqual(step(9, label="Idle")["exercise"], "unknown")
        self.assertEqual(step(10, label="Push-up")["exercise"], "unknown")
        self.assertEqual(step(11, label="Push-up")["exercise"], "pushup")
