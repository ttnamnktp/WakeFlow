"""Single runtime loop: video -> feature events -> config-registered consumers.

No TSM / optical-flow / MediaPipe-specific imports or topic branching belongs
here. Consumers for CSV, GUI, and future stage-3 outputs are plugins too.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import cv2

from app.consumers.interface import FrameContext
from app.consumers.registry import configured_consumers
from core.feature_store import TemporalFeatureStore
from core.module_registry import configured_modules
from core.pipeline import FeaturePipeline
from core.video_source import VideoSource
from core.reasoning_registry import configured_reasoners
from core.reasoning_pipeline import ReasoningPipeline


def run_pipeline(args, cfg: dict, source) -> None:
    pipeline_cfg = cfg.get('feature_pipeline', {})
    store_cfg = pipeline_cfg.get('store', {})
    registered = configured_modules(cfg)
    engine = FeaturePipeline(
        registered,
        store=TemporalFeatureStore(
            max_events_per_topic=int(store_cfg.get('max_events_per_topic', 240)),
            max_events_by_topic=store_cfg.get('max_events_by_topic', {'flow.observation': 2}),
        ),
    )
    enabled_modules = {r.name for r in registered}
    reasoners = configured_reasoners(cfg)

    reasoning = ReasoningPipeline(
        modules=reasoners,
        store=engine.store,
    )
    run_dir = Path(cfg['logging']['run_root']) / (
        'run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        'stage': 'feature_pipeline_v2',
        'mode': 'pipeline',
        'video_source': str(source),
        'original_frame_is_unflipped_bgr': True,
        'modules': [r.name for r in registered],
        'module_target_fps': {r.name: r.scheduler.target_fps for r in registered},
        'notes': 'Tracking reference changes are NOT rep boundaries.',
        **engine.metadata(),
    }
    consumers = []
    try:
        consumers = configured_consumers(
            cfg, run_dir=run_dir, enabled_modules=enabled_modules,
            no_display=args.no_display,
        )
        metadata['consumers'] = [name for name, _ in consumers]
        for _, consumer in consumers:
            describe = getattr(consumer, 'metadata', None)
            if callable(describe):
                for key, value in describe().items():
                    if key in metadata:
                        raise ValueError(f'Duplicate metadata key: {key}')
                    metadata[key] = value
        (run_dir / 'run_metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        print('Logs:', run_dir)
        print('Enabled feature modules:', sorted(enabled_modules))
        print('Enabled consumers:', metadata['consumers'])
        if not args.no_display:
            print('Q=quit, R=reset tracking reference, C=calibrate directional flow (stand still)')

        with VideoSource(source) as video:
            while True:
                packet = video.read()
                if packet is None:
                    break
                # Stage 2: Feature Extraction
                feature_events = engine.process_frame(packet)

                # Stage 3: Temporal Reasoning
                reasoning_events = reasoning.process_frame(
                    packet,
                    feature_events,
                )

                # All events are now available to Stage 4
                events = feature_events + reasoning_events
                context = FrameContext(
                    packet=packet, events=events, store=engine.store,
                    module_calls=dict(engine.counts),
                )
                for _, consumer in consumers:
                    consumer.process(context)

                if not args.no_display:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    if key in (ord('c'), ord('C')):
                        handled = engine.send_command('calibrate_directional')
                        if handled:
                            print('Directional calibration requested:', handled)
                    if key == ord('r'):
                        handled = engine.send_command('reset_reference')
                        if handled:
                            print('Reference reset requested:', handled)
                if args.max_frames > 0 and packet.frame_id + 1 >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print('Interrupted by user')
    finally:
        for _, consumer in reversed(consumers):
            close = getattr(consumer, 'close', None)
            if callable(close):
                close()
        for _, reasoner in reversed(reasoners):
            close = getattr(reasoner, "close", None)
            if callable(close):
                close()
        for registered_module in reversed(registered):
            close = getattr(registered_module.module, "close", None)
            if callable(close):
                close()
        if not args.no_display:
            cv2.destroyAllWindows()
        metadata['module_calls'] = dict(engine.counts)
        metadata['topics_seen'] = engine.store.topics()
        (run_dir / 'run_metadata.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

    print('Feature pipeline finished. Module calls:', engine.counts)
    print('Observed topics:', engine.store.topics())
    print('Signal index:', run_dir / 'signal_events.csv')
