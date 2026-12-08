
"""Layer 3: Experimental online Runia-inspired wavelet counter.

Returns a cycle-count estimate, not an exact rep-completed event.
Assumes a dominant periodic motion within the observed video.
"""

from collections import deque

import numpy as np
from dataclasses import dataclass
from typing import Optional

from core.signal_event import SignalEvent

@dataclass(frozen=True)
class WaveletOutput:
    status: str
    frequency_hz: Optional[float]
    cycle_count_estimate: float
    evaluated_at_s: Optional[float]
    selected_pixels: int

    # New diagnostic fields
    diagnostic_time_s: float
    motion_rms: Optional[float]
    spectral_concentration: Optional[float]
    frequency_consistency: Optional[float]
    periodic_gate_passed: bool

class WaveletCounter:
    def __init__(
        self,
        input_topic="flow.differential",
        output_topic="count.wavelet",
        window_s=12.0,
        min_history_s=5.0,
        update_every_s=0.5,
        eval_lag_s=2.0,
        min_hz=0.35,
        max_hz=1.5,
        num_freqs=20,
        min_coverage=0.70,
        bootstrap_from_start=True,
        min_motion_rms=0.10,
        min_spectral_concentration=0.16,
        min_frequency_consistency=0.60,
        max_integration_gap_s=1.5,
    ):
        self.input_topic = input_topic
        self.output_topic = output_topic

        self.window_s = float(window_s)
        self.min_history_s = float(min_history_s)
        self.update_every_s = float(update_every_s)
        self.eval_lag_s = float(eval_lag_s)

        self.freqs = np.geomspace(
            float(min_hz), float(max_hz), int(num_freqs)
        )
        self.min_coverage = float(min_coverage)
        self.bootstrap_from_start = bool(bootstrap_from_start)
        self.min_motion_rms = float(min_motion_rms)
        self.min_spectral_concentration = float(min_spectral_concentration)
        self.min_frequency_consistency = float(min_frequency_consistency)
        self.max_integration_gap_s = float(max_integration_gap_s)
        if self.min_motion_rms < 0 or self.max_integration_gap_s <= 0:
            raise ValueError("Invalid motion/integration thresholds")
        if not (0 <= self.min_spectral_concentration <= 1):
            raise ValueError("Spectral concentration threshold must be in [0, 1]")
        if not (0 <= self.min_frequency_consistency <= 1):
            raise ValueError("Frequency consistency threshold must be in [0, 1]")

        # Bounded temporal history: (timestamp, six maps)
        self.buffer = deque()
        self.start_s = None
        self.last_update_s = None
        self.last_eval_s = None
        self.last_frequency = None
        self.cumulative_cycles = 0.0

    def process(self, context):
        # 1. Read Layer-2 events
        incoming = [
            e for e in context.feature_events
            if e.topic == self.input_topic
        ]

        if not incoming:
            return []

        # 2. Update temporal buffer
        for event in incoming:
            t = float(event.timestamp_s)
            maps = np.asarray(
                event.payload.maps, dtype=np.float32
            )

            if maps.ndim != 3 or maps.shape[0] != 6:
                raise ValueError(
                    "Expected six motion maps (6, H, W)"
                )

            if self.buffer and t <= self.buffer[-1][0]:
                continue

            if self.start_s is None:
                self.start_s = t

            self.buffer.append((t, maps))

            while (
                self.buffer
                and t - self.buffer[0][0] > self.window_s
            ):
                self.buffer.popleft()

        if not self.buffer:
            return []

        t = self.buffer[-1][0]

        # 3. Limit wavelet computation frequency
        if (
            self.last_update_s is not None
            and t - self.last_update_s < self.update_every_s
        ):
            return []

        self.last_update_s = t

        diagnostic_time_s = t - self.eval_lag_s

        if diagnostic_time_s < self.buffer[0][0]:
            diagnostic_time_s = t

        motion_rms = self._motion_rms(diagnostic_time_s)

        result = {
            "status": "warming_up",
            "frequency_hz": None,
            "cycle_count_estimate": round(
                self.cumulative_cycles, 3
            ),
            "evaluated_at_s": None,
            "selected_pixels": 0,

            "diagnostic_time_s": round(diagnostic_time_s, 3),
            "motion_rms": (
                round(motion_rms, 5)
                if motion_rms is not None else None
            ),
            "spectral_concentration": None,
            "frequency_consistency": None,
            "periodic_gate_passed": False,
        }

        # 4. Wavelet frequency estimation
        if (
            t - self.buffer[0][0] >= self.min_history_s
        ):
            measurement = self._estimate()

            if measurement is not None:
                (
                    f,
                    measured_at,
                    selected,
                    concentration,
                    consistency,
                ) = measurement

                # 5. Experimental WakeFlow gate, not a part of Runia.
                # Evaluate frequency even when the gate fails, for diagnostics.
                reliable = (
                    motion_rms is not None
                    and np.isfinite(motion_rms)
                    and motion_rms >= self.min_motion_rms
                    and concentration >= self.min_spectral_concentration
                    and consistency >= self.min_frequency_consistency
                )
                if reliable:
                    if self.last_eval_s is not None:
                        gap = measured_at - self.last_eval_s
                        if 0 < gap <= self.max_integration_gap_s:
                            self.cumulative_cycles += (
                                gap * (f + self.last_frequency) / 2
                            )
                    # No backward bootstrap and no integration after a gap.
                    self.last_eval_s = measured_at
                    self.last_frequency = f
                else:
                    self.last_eval_s = None
                    self.last_frequency = None

                result.update({
                    "status": "estimated",
                    "frequency_hz": round(f, 4),
                    "cycle_count_estimate": round(
                        self.cumulative_cycles, 3
                    ),
                    "evaluated_at_s": round(measured_at, 3),
                    "selected_pixels": selected,
                    "periodic_gate_passed": bool(reliable),
                    "spectral_concentration": round(
                        concentration, 5
                    ),
                    "frequency_consistency": round(
                        consistency, 5
                    ),
                })
            else:
                # No valid measurement.
                # Do not connect the next estimate to the old one.
                self.last_eval_s = None
                self.last_frequency = None
                result["status"] = "no_signal"

        latest = incoming[-1]

        return [
            SignalEvent(
                topic=self.output_topic,
                frame_id=latest.frame_id,
                timestamp_s=latest.timestamp_s,
                payload=WaveletOutput(**result),
            )
]

    def _estimate(self):
        # 1. Convert stored maps into temporal tensor
        times = np.array(
            [item[0] for item in self.buffer],
            dtype=np.float64,
        )

        x = np.stack(
            [item[1] for item in self.buffer],
            axis=0,
        )  # (T, 6, H, W)

        if len(times) < 10 or np.max(np.abs(x)) < 1.e-5:
            return None

        # Timestamp-based integration weights
        dt = np.gradient(times)

        eval_at = times[-1] - self.eval_lag_s
        if eval_at <= times[0]:
            return None

        tau = times - eval_at

        # 2. Complex Morlet CWT at multiple frequencies
        # Mother wavelet: exp(i*w0*eta)*exp(-eta^2/2)
        # w0 = 6, as in Runia et al.
        powers = []

        for f in self.freqs:
            fourier_factor = 4 * np.pi / (6 + np.sqrt(38))
            scale_s = 1.0 / (fourier_factor * f)

            gaussian = np.exp(
                -0.5 * (tau / scale_s) ** 2
            )

            # Experimental guard against incomplete wavelet
            # support near temporal window boundaries.
            coverage = np.sum(gaussian * dt) / (
                scale_s * np.sqrt(2 * np.pi)
            )
            if coverage < self.min_coverage:
                continue

            weights = (
                dt
                * gaussian
                * np.exp(-1j * 6.0 * tau / scale_s)
                / np.sqrt(scale_s)
            ).astype(np.complex64)

            coefficient = np.tensordot(
                weights, x, axes=(0, 0)
            )  # (6, H, W)

            powers.append(
                (float(f), np.abs(coefficient) ** 2)
            )

        if len(powers) < 3:
            return None

        frequencies = np.array(
            [item[0] for item in powers]
        )

        P = np.stack(
            [item[1] for item in powers], axis=0
        )  # (frequencies, 6, H, W)

        # 3. Maximum wavelet power for each motion map
        max_power = P.max(axis=0)       # (6, H, W)
        best_freq_idx = P.argmax(axis=0)

        # 4. Combine six motion representations
        combined_power = max_power.sum(axis=0)  # (H, W)

        if combined_power.max() <= 1.e-9:
            return None

        # 5. Spatial segmentation by mean power
        spatial_mask = (
            combined_power > combined_power.mean()
        )

        if not spatial_mask.any():
            return None

        # 6. Dominant frequency for each selected location
        best_channel = max_power.argmax(axis=0)

        idx_map = np.take_along_axis(
            best_freq_idx,
            best_channel[None],
            axis=0,
        )[0]

        selected_frequencies = frequencies[
            idx_map[spatial_mask]
        ]

        # 7. Median pooling -> instantaneous frequency
        frequency_hz = float(
            np.median(selected_frequencies)
        )

        # Diagnostic 1: Spectral concentration
        # Aggregate wavelet power over the selected spatial region.
        spectrum = P[:, :, spatial_mask].sum(axis=(1, 2))

        total_spectral_power = float(spectrum.sum())

        if total_spectral_power > 1e-12:
            spectral_concentration = float(
                spectrum.max() / total_spectral_power
            )
        else:
            spectral_concentration = 0.0


        # Diagnostic 2: Spatial frequency consistency
        # Proportion of selected locations agreeing within one bin
        # of the median dominant-frequency index.
        selected_indices = idx_map[spatial_mask]

        median_idx = int(np.median(selected_indices))

        frequency_consistency = float(
            np.mean(
                np.abs(selected_indices - median_idx) <= 1
            )
        )

        return (
            frequency_hz,
            float(eval_at),
            int(spatial_mask.sum()),
            spectral_concentration,
            frequency_consistency,
        )

    def _motion_rms(self, at_s, half_window_s=0.5):
        """
        RMS motion magnitude around a video timestamp.

        Uses channels 0 and 1: horizontal and vertical flow.
        """
        samples = [
            maps[:2]
            for timestamp, maps in self.buffer
            if abs(timestamp - at_s) <= half_window_s
        ]

        if not samples:
            return None

        flow = np.stack(samples, axis=0).astype(np.float64)
        # Shape: (T, 2, H, W)

        squared_magnitude = np.sum(flow ** 2, axis=1)

        return float(np.sqrt(np.mean(squared_magnitude)))