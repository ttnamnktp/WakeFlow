"""Thin transport adapter; does NOT modify Online TSM or its model/cache.

Only loads torch/model when this plugin is enabled, preserving the independent
flow-only demo path. Classes/warmup/smoothing come from existing config.yaml.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

from core.data_types import FramePacket
from core.signal_event import SignalEvent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class TSMAdapter:
    def __init__(self, *, tsm_dir: str, checkpoint: str,
                 classes: Sequence[str], warmup_frames: int,
                 logit_avg_window: int, device: str = 'auto'):
        # Lazy import is intentional: Flow and Pose can run without torch.
        from modules.recognition.online_tsm import OnlineTSMRecognizer
        self.recognizer = OnlineTSMRecognizer(
            tsm_dir=tsm_dir,
            checkpoint=checkpoint,
            classes=classes,
            warmup_frames=int(warmup_frames),
            logit_avg_window=int(logit_avg_window),
            device=device,
        )

    def process(self, frame: FramePacket):
        result = self.recognizer.process(frame)
        return [SignalEvent('action.tsm', frame.frame_id, frame.timestamp_s, result)]

    def metadata(self):
        model = self.recognizer
        return {'recognition': {
            'model_dir': str(model.model_dir),
            'checkpoint': str(model.checkpoint_path),
            'checkpoint_sha256': _sha256(model.checkpoint_path),
            'device': str(model.device),
            'classes': list(model.classes),
            'warmup_frames': model.warmup_frames,
            'logit_avg_window': model.logit_avg_window,
            'image_input': 'original unflipped camera BGR',
        }}
