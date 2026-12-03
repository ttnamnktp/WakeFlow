"""Display signed-flow diagnostics independently from the existing pose preview."""
import cv2


class DirectionalPreviewConsumer:
    def __init__(self, *, run_dir, mirror_preview=False,
                 window_name='WakeFlow - Directional Flow Counter'):
        self.window_name = window_name
        self.mirror = mirror_preview
        self.opened = False

    def process(self, context):
        event = context.store.latest('decision.directional_count',
                                     now_s=context.packet.timestamp_s, max_age_s=0.5)
        image = context.packet.bgr.copy()
        if self.mirror:
            image = cv2.flip(image, 1)
        h, w = image.shape[:2]
        lines = ['Waiting for directional flow.']
        if event is not None:
            p = event.payload
            f = p['flow'] or {}
            roi = f.get('roi_pixels')
            if roi:
                x1, y1, x2, y2 = roi
                if self.mirror:
                    x1, x2 = w - x2, w - x1
                cv2.rectangle(image, (x1, y1), (x2-1, y2-1), (80, 220, 100), 2)
            lines = [
                f"Exercise: {p['exercise']} | Phase: {p['phase']} | Gate: {p['gate_open']}",
                f"Flow cycles: {p['count']} | Squat: {p['counts_by_exercise']['squat']} | Push-up: {p['counts_by_exercise']['pushup']}",
                f"Signed speed: {p['speed']:+.3f} ROI heights/s (positive = down)",
                f"Down travel: {p['down_excursion']:.3f} | Up travel: {p['up_excursion']:.3f}",
                f"Active pixels: {f.get('active_fraction', 0):.1%} | Coherence: {f.get('coherence', 0):.2f}",
                f"Valid: {f.get('valid')} | Raw: {f.get('raw_speed', 0):+.3f} | Noise floor: {f.get('noise_floor', 0):.4f}",
                f"Stillness: {p.get('still_s', 0):.2f}/{p.get('initial_still_s', .3):.2f}s | Calibration: {f.get('calibration_state', 'unknown')}",
                'Flow: ' + f.get('reason', ''),
                'Counter: ' + p['issue'],
                'C: calibrate while extended and STILL for 2 seconds. Q: quit.',
                'Fixed ROI only. Pause briefly at the top of each rep.',
            ]
            if p['last_result']:
                r = p['last_result']
                lines.append(f"Last attempt {r['attempt']}: {'COUNTED' if r['accepted'] else 'REJECTED'} | {r['reason']}")
        scale = max(0.3, min(0.55, w / 1300))
        for i, line in enumerate(lines):
            while line and cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > w - 20:
                line = line[:-1]
            y = 22 + i * 22
            if y + 5 >= h:
                break
            cv2.rectangle(image, (5, y - 17), (w - 5, y + 5), (20, 20, 20), -1)
            cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (100, 235, 190), 1, cv2.LINE_AA)
        cv2.imshow(self.window_name, image)
        self.opened = True

    def close(self):
        if self.opened:
            cv2.destroyWindow(self.window_name)
            self.opened = False
