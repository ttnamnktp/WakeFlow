"""
This is used for mock testing
"""
from dataclasses import dataclass

from core.signal_event import SignalEvent
from core.reasoning_interface import ReasoningContext


@dataclass(frozen=True)
class DarknessOutput:
    dark_count: int
    is_dark: bool
    dark_elapsed_s: float
    count_incremented: bool


class DarknessCounter:

    def __init__(
        self,
        threshold: float = 40.0,
        min_dark_s: float = 3.0,
        input_topic: str = "image.pixel_mean",
        output_topic: str = "decision.darkness",
    ):
        self.threshold = threshold
        self.min_dark_s = min_dark_s
        self.input_topic = input_topic
        self.output_topic = output_topic

        self.dark_count = 0
        self.dark_since_s = None
        self.counted_current_episode = False

    def process(self, context: ReasoningContext):

        # 1. Get new observations from Stage 2
        observations = [
            event
            for event in context.feature_events
            if event.topic == self.input_topic
        ]

        if not observations:
            return []

        event = observations[-1]
        mean = event.payload.mean_value
        timestamp = event.timestamp_s

        # 2. Determine whether the image is dark
        is_dark = mean < self.threshold

        duration = 0.0
        triggered = False

        # 3. Update temporal state
        if is_dark:
            if self.dark_since_s is None:
                self.dark_since_s = timestamp
                self.counted_current_episode = False

            duration = max(
                0.0,
                timestamp - self.dark_since_s
            )

            if (
                duration >= self.min_dark_s
                and not self.counted_current_episode
            ):
                self.dark_count += 1
                self.counted_current_episode = True
                triggered = True

        else:
            self.dark_since_s = None
            self.counted_current_episode = False

        # 4. Produce a decision output
        output = DarknessOutput(
            dark_count=self.dark_count,
            is_dark=is_dark,
            dark_elapsed_s=duration,
            count_incremented=triggered,
        )

        # 5. Publish the decision
        return [
            SignalEvent(
                topic=self.output_topic,
                frame_id=event.frame_id,
                timestamp_s=timestamp,
                payload=output,
            )
        ]