"""New opt-in application runner for the config-driven Stage-2 feature pipeline.

Legacy --mode core/tsm/flow/both remain untouched for regression comparison.
No algorithm-specific implementation is imported into the generic engine.
Known Stage-4 loggers and visualizations remain available; newly added topics
are always recorded generically in signal_events.csv without a code change.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import cv2

from core.feature_store import TemporalFeatureStore
from core.module_registry import configured_modules
from core.pipeline import FeaturePipeline
from core.video_source import VideoSource


class EventIndexLogger:
    """Lightweight topic/frame/time index; never serialize huge dense arrays."""

    def __init__(self, path: Path):
        self.fp = path.open('w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.fp)
        self.writer.writerow(['topic', 'frame_id', 'timestamp_s', 'payload_type'])

    def write(self, event):
        self.writer.writerow([event.topic, event.frame_id,
                              f'{event.timestamp_s:.6f}', type(event.payload).__name__])

    def close(self):
        self.fp.flush()
        self.fp.close()


def run_pipeline(args, cfg: dict, source) -> None:
    pipeline_cfg = cfg.get('feature_pipeline', {})
    store_cfg = pipeline_cfg.get('store', {})
    overrides = {'tsm': {}}
    if args.tsm_dir is not None:
        overrides['tsm']['tsm_dir'] = args.tsm_dir
    if args.checkpoint is not None:
        overrides['tsm']['checkpoint'] = args.checkpoint

    registered = configured_modules(cfg, overrides=overrides)
    engine = FeaturePipeline(
        registered,
        store=TemporalFeatureStore(
            max_events_per_topic=int(store_cfg.get('max_events_per_topic', 240)),
            max_events_by_topic=store_cfg.get('max_events_by_topic',
                                            {'flow.observation': 2}),
        ),
    )
    loaded = {r.name: r for r in registered}
    tsm_on = 'tsm' in loaded
    flow_on = 'optical_flow' in loaded
    run_dir = None
    tsm_logger = motion_logger = event_logger = flow_dashboard = None
    scheduled_count = 0

    metadata = {
        'stage': 'feature_pipeline_v1',
        'mode': 'pipeline',
        'video_source': str(source),
        'original_frame_is_unflipped_bgr': True,
        'modules': [r.name for r in registered],
        'module_target_fps': {r.name: r.scheduler.target_fps for r in registered},
        'notes': 'Tracking epoch is NOT a rep boundary. PoseMock is synthetic.',
    }
    metadata.update(engine.metadata())
    if flow_on:
        metadata['flow_logging'] = {
            k: cfg['logging'][k] for k in
            ('log_tracks', 'save_fields', 'field_save_every', 'field_downsample')
        }
        metadata['flow_visualization'] = dict(cfg['flow_visualization'])

    try:
        if registered:
            run_dir = (Path(cfg['logging']['run_root']) /
                       ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
            run_dir.mkdir(parents=True, exist_ok=True)
            event_logger = EventIndexLogger(run_dir / 'signal_events.csv')
            if tsm_on:
                # Imports remain lazy; flow-only mode needs no torch.
                from experiment_logger.signal_logger import TSMCSVLogger
                tsm_logger = TSMCSVLogger(run_dir / 'tsm_inference.csv')
            if flow_on:
                from experiment_logger.motion_logger import MotionCSVLogger
                from visualization.dashboard import FlowDashboard
                lcfg = cfg['logging']
                motion_logger = MotionCSVLogger(
                    run_dir,
                    log_tracks=bool(lcfg['log_tracks']),
                    save_fields=bool(lcfg['save_fields']),
                    field_save_every=int(lcfg['field_save_every']),
                    field_downsample=int(lcfg['field_downsample']),
                )
                vcfg = cfg['flow_visualization']
                flow_dashboard = FlowDashboard(
                    history=int(vcfg['history']),
                    grid_step=int(vcfg['grid_step']),
                    arrow_scale=float(vcfg['arrow_scale']),
                    arrow_threshold=float(vcfg['arrow_threshold']),
                )
            (run_dir / 'run_metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            print('Logs:', run_dir)

        print('Enabled feature modules:', list(loaded))
        print('Q=quit, R=reset tracking reference (if supported)')
        with VideoSource(source) as video:
            while True:
                packet = video.read()
                if packet is None:
                    break

                events = engine.process_frame(packet)
                by_topic = {event.topic: event.payload for event in events}
                for event in events:
                    if event_logger is not None:
                        event_logger.write(event)

                if tsm_logger is not None and 'action.tsm' in by_topic:
                    tsm_logger.write(by_topic['action.tsm'])
                    scheduled_count += 1

                if motion_logger is not None and (
                        'flow.observation' in by_topic and
                        'motion.summary' in by_topic):
                    motion_logger.write(by_topic['flow.observation'],
                                        by_topic['motion.summary'])

                if not args.no_display:
                    from visualization.dashboard import render_action_preview
                    # Keep familiar Stage-2 UI for the original TSM plugin.
                    recognizer = getattr(loaded['tsm'].module, 'recognizer', None) \
                        if tsm_on else None
                    preview = render_action_preview(
                        packet, manager_count=engine.counts.get('tsm', 0),
                        scheduled='action.tsm' in by_topic,
                        recognizer=recognizer,
                        mirror_preview=bool(cfg['display']['mirror_preview']),
                        flow_enabled=flow_on,
                    )
                    # Generic topic display: a newly registered module can be
                    # observed without teaching the app its payload type.
                    topics = ', '.join(engine.store.topics())
                    cv2.putText(preview, f'Topics: {topics[:90]}',
                                (15, preview.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 0), 1)
                    cv2.imshow('Exercise Monitor - Main', preview)
                    if (flow_dashboard is not None and
                            'flow.observation' in by_topic and
                            'motion.summary' in by_topic):
                        flow_view = flow_dashboard.render(
                            packet, by_topic['flow.observation'],
                            by_topic['motion.summary'],
                            mirror_preview=bool(cfg['display']['mirror_preview']),
                        )
                        cv2.imshow('Exercise Monitor - Optical Flow',
                                   cv2.resize(flow_view, (480, 765)))
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    if key == ord('r'):
                        handled = engine.send_command('reset_reference')
                        if handled:
                            print('Reference reset requested:', handled)

                if args.max_frames > 0 and packet.frame_id + 1 >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print('Interrupted by user')
    finally:
        for logger in (tsm_logger, motion_logger, event_logger):
            if logger is not None:
                logger.close()
        cv2.destroyAllWindows()

        if run_dir is not None:
            metadata['module_calls'] = dict(engine.counts)
            metadata['topics_seen'] = engine.store.topics()
            (run_dir / 'run_metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Feature pipeline finished. Module calls:', engine.counts)
    print('Observed topics:', engine.store.topics())
    if run_dir is not None:
        print('Signal index:', run_dir / 'signal_events.csv')
