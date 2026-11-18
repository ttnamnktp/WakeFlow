
from dataclasses import dataclass

from core.data_types import FramePacket
from core.signal_event import SignalEvent


@dataclass(frozen=True)
class PixelMeanOutput:
    mean_value: float


class PixelMeanModule:

    def process(
        self, frame: FramePacket
    ) -> list[SignalEvent[PixelMeanOutput]]:

        # 1. Extract the mean pixel value
        mean_value = float(frame.bgr.mean())

        

        # 2. Create the module-specific output
        output = PixelMeanOutput(
            mean_value=mean_value
        )

        # 3. Wrap it in the shared interface
        return [
            SignalEvent(
                topic="image.pixel_mean",
                frame_id=frame.frame_id,
                timestamp_s=frame.timestamp_s,
                payload=output
            )
        ]
