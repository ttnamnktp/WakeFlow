
from types import SimpleNamespace

import numpy as np

from core.signal_event import SignalEvent
from reasoning.wavelet_counter import WaveletCounter
from modules.tracking.differential_flow_adapter import DifferentialFlowOutput


def test_wavelet_recovers_frequency():
    counter = WaveletCounter(
        window_s=12,
        min_history_s=5,
        min_hz=0.3,
        max_hz=1.4,
    )

    estimates = []

    # Synthetic periodic motion: 0.6 Hz over 20 seconds
    for i in range(200):
        t = i / 10.0

        maps = np.zeros((6, 12, 16), dtype=np.float32)

        # Only one spatial region contains periodic motion
        maps[0, 3:9, 4:12] = np.sin(
            2 * np.pi * 0.6 * t
        )

        event = SignalEvent(
            topic="flow.differential",
            frame_id=i,
            timestamp_s=t,
            payload=DifferentialFlowOutput(maps=maps),
        )

        context = SimpleNamespace(
            feature_events=[event]
        )

        outputs = counter.process(context)

        if outputs:
            result = outputs[0].payload

            if result.status == "estimated":
                estimates.append(
                    result.frequency_hz
                )

    assert estimates, "No frequency estimates"

    estimated_frequency = np.median(estimates[-5:])

    assert abs(estimated_frequency - 0.6) < 0.09

    assert counter.last_eval_s is not None
    assert abs(
        counter.cumulative_cycles
        - 0.6 * counter.last_eval_s
    ) < 1.5

    print("Estimated frequency:", estimated_frequency)
    print("Evaluated at:", counter.last_eval_s)
    print("Estimated cycles:", counter.cumulative_cycles)


if __name__ == "__main__":
    test_wavelet_recovers_frequency()
