"""Record current flow diagnostics and new cycle outcomes for evaluation."""
import csv
from pathlib import Path


class DirectionalCSVConsumer:
    def __init__(self, *, run_dir):
        self.file = (Path(run_dir) / 'directional_count.csv').open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow(['timestamp_s', 'exercise', 'phase', 'count', 'attempts',
                              'speed', 'gate_open', 'flow_valid', 'active_fraction',
                              'coherence', 'sample_dt_s', 'down_excursion', 'up_excursion',
                              'new_result', 'result_start_s', 'result_end_s', 'reason'])
        self.last_attempt = {}

    def process(self, context):
        for event in context.events:
            if event.topic != 'decision.directional_count':
                continue
            p = event.payload
            flow = p['flow'] or {}
            result = p['last_result'] or {}
            key = p['exercise']
            new = bool(result) and result['attempt'] != self.last_attempt.get(key)
            if new:
                self.last_attempt[key] = result['attempt']
                print(
                    f"[flow] {key} | count={result['count']} | "
                    f"accepted={result['accepted']} | "
                    f"down={result['down_excursion']:.3f} | "
                    f"up={result['up_excursion']:.3f} | "
                    f"duration={result['duration_s']:.2f}s | "
                    f"{result['reason']}"
                )
            self.writer.writerow([
                event.timestamp_s, key, p['phase'], p['count'], p['attempts'],
                p['speed'], p['gate_open'], flow.get('valid'), flow.get('active_fraction'),
                flow.get('coherence'), flow.get('sample_dt_s'), p['down_excursion'], p['up_excursion'],
                result.get('accepted') if new else '',
                result.get('start_s') if new else '', result.get('end_s') if new else '',
                result.get('reason') if new else p['issue'],
            ])
            if new:
                self.file.flush()

    def close(self):
        self.file.close()
