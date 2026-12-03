"""Extract signed flow in a FIXED ROI. Original camera frames are not mutated."""
from math import cos, sin, radians

import cv2
import numpy as np

from core.signal_event import SignalEvent


class DirectionalFlowAdapter:
    def __init__(self, *, roi=(0.15, 0.05, 0.85, 0.95), flow_width=192,
                 axis_degrees=90.0, polarity=1.0, min_pixel_speed=0.012,
                 min_coherence=0.45, min_active_fraction=0.015, max_gap_s=0.45,
                 auto_calibrate=False, calibration_s=2.0, noise_multiplier=2.5,
                 max_calibration_noise=0.025):
        if len(roi) != 4 or not 0 <= roi[0] < roi[2] <= 1 or not 0 <= roi[1] < roi[3] <= 1:
            raise ValueError("roi must be normalized [left, top, right, bottom]")
        if flow_width < 32 or polarity not in (-1, 1):
            raise ValueError("Invalid flow resolution or polarity")
        if not 0 <= min_coherence <= 1 or not 0 < min_active_fraction <= 1:
            raise ValueError("Invalid activity/coherence settings")
        if min_pixel_speed <= 0 or max_gap_s <= 0:
            raise ValueError("Speed and time limits must be positive")
        self.roi = tuple(roi)
        self.flow_width = int(flow_width)
        self.axis = np.array([cos(radians(axis_degrees)), sin(radians(axis_degrees))])
        self.polarity = float(polarity)
        self.min_pixel_speed = float(min_pixel_speed)
        self.min_coherence = float(min_coherence)
        self.min_active_fraction = float(min_active_fraction)
        self.max_gap_s = float(max_gap_s)
        self.previous = None
        self.previous_at = None
        self.epoch = 0
        if calibration_s <= 0 or noise_multiplier <= 1 or max_calibration_noise <= 0:
            raise ValueError("Invalid calibration settings")
        self.calibration_s = float(calibration_s)
        self.noise_multiplier = float(noise_multiplier)
        self.max_calibration_noise = float(max_calibration_noise)
        self.effective_pixel_speed = self.min_pixel_speed
        self.calibration_id = 0
        self.calibrating = bool(auto_calibrate)
        self.calibration_started_at = None
        self.calibration_samples = []
        self.calibration_state = "pending" if auto_calibrate else "not_calibrated"
        self.calibration_issue = ""

    def process(self, frame):
        h, w = frame.bgr.shape[:2]
        left, top, right, bottom = self.roi
        x1, y1 = int(left * w), int(top * h)
        x2, y2 = int(right * w), int(bottom * h)
        crop = frame.bgr[y1:y2, x1:x2]
        if crop.size == 0:
            raise ValueError("ROI has no pixels at the input resolution")
        fh = max(24, round(self.flow_width * crop.shape[0] / crop.shape[1]))
        gray = cv2.cvtColor(cv2.resize(crop, (self.flow_width, fh)), cv2.COLOR_BGR2GRAY)
        now = frame.timestamp_s
        dt = None if self.previous_at is None else now - self.previous_at
        out = dict(valid=False, speed=0.0, energy=0.0, coherence=0.0,
                   active_fraction=0.0, roi_pixels=(x1, y1, x2, y2),
                   epoch=self.epoch, sample_dt_s=dt, reason="Initializing flow.",
                   raw_speed=0.0, noise_floor=self.effective_pixel_speed,
                   calibration_id=self.calibration_id, calibration_state=self.calibration_state,
                   calibration_elapsed_s=0.0, texture_fraction=0.0)
        if (self.previous is not None and self.previous.shape == gray.shape
                and dt is not None and 0 < dt <= self.max_gap_s):
            flow = cv2.calcOpticalFlowFarneback(
                self.previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0,
            )
            # Normalize displacement using ROI height and actual elapsed time.
            velocity = flow / (fh * dt)
            magnitude = np.linalg.norm(velocity, axis=2)
            gx = cv2.Sobel(self.previous, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(self.previous, cv2.CV_32F, 0, 1)
            textured = np.hypot(gx, gy) >= 8.0
            textured[:3] = textured[-3:] = False
            textured[:, :3] = textured[:, -3:] = False
            out['texture_fraction'] = float(np.mean(textured))
            calibrating_this_frame = self.calibrating
            if calibrating_this_frame:
                if np.count_nonzero(textured) < 20:
                    self.calibration_samples = []
                    self.calibration_started_at = None
                    out['reason'] = "Calibration needs more image texture."
                else:
                    if self.calibration_started_at is None:
                        self.calibration_started_at = now
                    elapsed = now - self.calibration_started_at
                    self.calibration_samples.append(float(np.quantile(magnitude[textured], .95)))
                    out['calibration_elapsed_s'] = elapsed
                    out['reason'] = "Calibrating noise: stand extended and keep the camera still."
                    self.calibration_state = "calibrating"
                    if elapsed >= self.calibration_s and len(self.calibration_samples) >= 8:
                        noise = float(np.quantile(self.calibration_samples, .75))
                        self.calibrating = False
                        if noise > self.max_calibration_noise:
                            # Retry a fresh calibration window.
                            # Do not arm the counter or increase thresholds.
                            self.calibration_state = "calibrating"
                            self.calibrating = True
                            self.calibration_started_at = None
                            self.calibration_samples = []

                            self.calibration_issue = (
                                f"Stillness not confirmed "
                                f"(noise={noise:.4f}, "
                                f"limit={self.max_calibration_noise:.4f}). "
                                "Retrying automatically; keep still."
                            )

                            out["reason"] = self.calibration_issue
                        else:
                            self.effective_pixel_speed = max(self.min_pixel_speed, noise * self.noise_multiplier)
                            self.calibration_id += 1
                            self.calibration_state = "calibrated"
                            self.calibration_issue = ""
                            out['reason'] = "Noise calibration complete. Ready to start from the extended posture."
                            print(f"[flow] Calibration complete: noise_floor={self.effective_pixel_speed:.4f}")
                out['calibration_state'] = self.calibration_state
            if np.count_nonzero(textured) < 20:
                out["reason"] = "Insufficient image texture."

            else:
                active = textured & (
                    magnitude >= self.effective_pixel_speed
                )
                fraction = float(np.mean(active))
                out['active_fraction'] = fraction
                out['valid'] = True
                if fraction < self.min_active_fraction:
                    out['reason'] = "No substantial motion."
                else:
                    vectors = velocity[active]
                    projected = self.polarity * (vectors @ self.axis)
                    lo, hi = np.quantile(projected, [0.1, 0.9])
                    selected = projected[(projected >= lo) & (projected <= hi)]
                    speed = float(np.mean(selected))
                    energy = float(np.mean(np.linalg.norm(vectors, axis=1)))
                    coherence = abs(speed) / max(float(np.mean(np.abs(selected))), 1e-8)
                    out.update(speed=speed, raw_speed=speed, energy=energy, coherence=coherence,
                               reason="Directional motion.")
                    # Sideways or conflicting motion must not look like a pause.
                    if coherence < self.min_coherence or abs(speed) < 0.25 * energy:
                        out.update(valid=False, speed=0.0,
                                   reason="Conflicting motion or motion outside the selected axis.")
        elif self.previous is not None:
            out['reason'] = "Frame gap or image size changed; flow reset."
        if self.previous is not None and (dt is None or dt <= 0 or dt > self.max_gap_s or self.previous.shape != gray.shape):
            if self.calibrating:
                self.calibration_samples = []
                self.calibration_started_at = None
        out.update(
            calibration_id=self.calibration_id,
            calibration_state=self.calibration_state,
            noise_floor=self.effective_pixel_speed,
            observed_at_s=now,

            calibration_reason=(
                (
                    self.calibration_issue
                    or "Calibrating: stand extended and keep still."
                )
                if self.calibrating
                else ""
            ),
        )
        self.previous = gray
        self.previous_at = now
        return [SignalEvent('motion.directional', frame.frame_id, now, out)]

    def handle_command(self, command):
        if command == "calibrate_directional":
            # Use the current posture as the starting posture.
            self.epoch += 1
            self.previous = None
            self.previous_at = None

            self.calibrating = False
            self.calibration_started_at = None
            self.calibration_samples.clear()
            self.calibration_issue = ""
            self.effective_pixel_speed = self.min_pixel_speed
            self.calibration_state = "manual"
            self.calibration_id += 1

            print("[flow] Starting posture confirmed. Ready to count.")
            return True
        if command == 'reset_reference':
            self.epoch += 1
            self.previous = None
            self.previous_at = None
            return True
        return False

    def metadata(self):
        return {'directional_flow': {
            'roi': self.roi, 'flow_width': self.flow_width,
            'axis': self.axis.tolist(), 'polarity': self.polarity,
            'speed_units': 'ROI heights per second',
            'calibration_s': self.calibration_s,
            'noise_multiplier': self.noise_multiplier,
            'max_calibration_noise': self.max_calibration_noise,
            'target_semantics': 'fixed ROI; no person detection or identity tracking',
        }}
