"""Stage 2 logger: one row per actual TSM inference (no duplicated logits)."""
from __future__ import annotations

import csv
from pathlib import Path

from modules.recognition.online_tsm import ActionOutput


class TSMCSVLogger:
    HEADERS = [
        'frame_id', 'timestamp_s', 'inference_index', 'ready',
        'raw_squat_logit', 'raw_pushup_logit',
        'raw_prob_squat', 'raw_prob_pushup',
        'avg_squat_logit', 'avg_pushup_logit',
        'avg_prob_squat', 'avg_prob_pushup', 'predicted_class',
        'inference_ms',
    ]

    def __init__(self, csv_path: str | Path):
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = csv_path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.fp)
        self.writer.writerow(self.HEADERS)
        self.rows = 0

    def write(self, result: ActionOutput):
        a = result.averaged_logits or ('', '')
        p = result.probabilities or ('', '')
        self.writer.writerow([
            result.frame_id, f'{result.timestamp_s:.6f}',
            result.inference_index, int(result.ready),
            *result.raw_logits, *result.raw_probabilities,
            *a, *p,
            result.predicted_class or '', f'{result.inference_ms:.3f}',
        ])
        self.rows += 1
        if self.rows % 30 == 0:
            self.fp.flush()

    def close(self):
        if not self.fp.closed:
            self.fp.flush()
            self.fp.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
