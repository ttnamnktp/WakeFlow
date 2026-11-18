"""Exercise Monitor — Stage 3.

Modes:
  core: Stage 1 only (no torch needed)
  tsm: Stage 2 regression mode (original Online TSM behavior)
  flow: Module 2 independently (no torch/model/checkpoint needed)
  both: one FramePacket stream -> TSM + optical flow, independent logs

No temporal fusion or rep counting yet. Q quits; R re-anchors flow ONLY.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import yaml

from core.frame_manager import FrameManager
from core.video_source import VideoSource


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--source', help='Override source: camera index or video filename')
    parser.add_argument('--tsm-dir', help='Directory containing mobilenet_v2_tsm.py')
    parser.add_argument('--checkpoint', help='File containing trained TSM weights')
    parser.add_argument('--mode', choices=('core', 'tsm', 'flow', 'both'), default='tsm')
    parser.add_argument('--no-display', action='store_true',
                        help='Useful for deterministic video-file replay / tests')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Stop after N decoded frames; 0 means no limit')
    return parser.parse_args()


def checkpoint_hash(path: Path) -> str:
    """Streaming SHA-256 compatible with Python 3.10; low memory use."""
    digest = hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    with Path(args.config).open('r', encoding='utf-8') as fp:
        cfg = yaml.safe_load(fp)

    source = cfg['video']['source']
    if args.source is not None:
        source = int(args.source) if args.source.isdecimal() else args.source

    run_tsm = args.mode in ('tsm', 'both')
    run_flow = args.mode in ('flow', 'both')
    manager = FrameManager(tsm_target_fps=float(cfg['scheduling']['tsm_target_fps']))
    mirror_preview = bool(cfg['display']['mirror_preview'])
    scheduled_count = 0

    recognizer = None
    tracker = None
    extractor = None
    flow_dashboard = None
    tsm_logger = None
    motion_logger = None
    run_dir = None
    metadata = {
        'stage': 3,
        'mode': args.mode,
        'video_source': str(source),
        'original_frame_is_unflipped_bgr': True,
        'tsm_target_fps': manager.tsm_target_fps if run_tsm else None,
        'notes': 'Tracking reference epoch is NOT an exercise rep boundary.',
    }

    try:
        if run_tsm or run_flow:
            run_root = Path(cfg['logging']['run_root'])
            run_dir = run_root / ('run_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            run_dir.mkdir(parents=True, exist_ok=True)

        if run_tsm:
            # Lazy import: --mode flow works without torch / checkpoint.
            from modules.recognition.online_tsm import OnlineTSMRecognizer
            from experiment_logger.signal_logger import TSMCSVLogger

            rcfg = cfg['recognition']
            recognizer = OnlineTSMRecognizer(
                tsm_dir=args.tsm_dir or rcfg['tsm_dir'],
                checkpoint=args.checkpoint or rcfg['checkpoint'],
                classes=rcfg['classes'],
                warmup_frames=int(rcfg['warmup_frames']),
                logit_avg_window=int(rcfg['logit_avg_window']),
                device=rcfg.get('device', 'auto'),
            )
            tsm_logger = TSMCSVLogger(run_dir / 'tsm_inference.csv')
            metadata['recognition'] = {
                'model_dir': str(recognizer.model_dir),
                'checkpoint': str(recognizer.checkpoint_path),
                'checkpoint_sha256': checkpoint_hash(recognizer.checkpoint_path),
                'device': str(recognizer.device),
                'classes': list(recognizer.classes),
                'warmup_frames': recognizer.warmup_frames,
                'logit_avg_window': recognizer.logit_avg_window,
                'image_input': 'original unflipped camera BGR',
            }
            print('TSM loaded:', recognizer.device)
            print('Checkpoint:', recognizer.checkpoint_path)
            print('TSM architecture source:', recognizer.model_dir)

        if run_flow:
            from modules.tracking.farneback import FarnebackTracker
            from modules.tracking.motion_signals import MotionSignalExtractor
            from experiment_logger.motion_logger import MotionCSVLogger
            from visualization.dashboard import FlowDashboard

            fcfg = cfg['tracking']
            tracker = FarnebackTracker(
                size_wh=tuple(fcfg['size_wh']),
                max_points=int(fcfg['max_points']),
                quality_level=float(fcfg['quality_level']),
                min_distance=float(fcfg['min_distance']),
                block_size=int(fcfg['block_size']),
                min_points=int(fcfg['min_points']),
                min_valid_fraction=float(fcfg['min_valid_fraction']),
                auto_reinitialize=bool(fcfg['auto_reinitialize']),
                **fcfg['farneback'],
            )
            extractor = MotionSignalExtractor()
            vcfg = cfg['flow_visualization']
            flow_dashboard = FlowDashboard(
                history=int(vcfg['history']),
                grid_step=int(vcfg['grid_step']),
                arrow_scale=float(vcfg['arrow_scale']),
                arrow_threshold=float(vcfg['arrow_threshold']),
            )
            lcfg = cfg['logging']
            motion_logger = MotionCSVLogger(
                run_dir,
                log_tracks=bool(lcfg['log_tracks']),
                save_fields=bool(lcfg['save_fields']),
                field_save_every=int(lcfg['field_save_every']),
                field_downsample=int(lcfg['field_downsample']),
            )
            metadata['tracking'] = dict(fcfg)
            metadata['tracking']['coordinate_system'] = '320x240 unflipped frame; x right, y down'
            metadata['tracking']['field_unit'] = 'pixel displacement per processed frame'
            metadata['tracking']['reference_semantics'] = (
                'full-frame auto-corners; first available frame; optionally reinitialize on loss'
            )
            metadata['flow_logging'] = {
                k: lcfg[k] for k in ('log_tracks', 'save_fields',
                                     'field_save_every', 'field_downsample')
            }
            metadata['flow_visualization'] = dict(vcfg)

        if run_dir is not None:
            (run_dir / 'run_metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
            )
            print('Logs:', run_dir)

        with VideoSource(source) as video:
            print(f'Input: {source!r} | mode={args.mode} | Q=quit | R=reset flow reference')
            while True:
                packet = video.read()
                if packet is None:
                    break

                # Full-frame Farneback on EACH available packet. No other capture.
                obs = motion = None
                if tracker is not None:
                    obs = tracker.process(packet)
                    motion = extractor.process(obs)
                    motion_logger.write(obs, motion)

                # Scheduling belongs solely to Core; TSM code is unchanged.
                scheduled = False
                tsm_result = None
                if run_tsm or args.mode == 'core':
                    scheduled = manager.should_run_tsm(packet)
                    if scheduled:
                        scheduled_count += 1
                        if recognizer is not None:
                            tsm_result = recognizer.process(packet)
                            tsm_logger.write(tsm_result)

                if not args.no_display:
                    from visualization.dashboard import render_action_preview
                    preview = render_action_preview(
                        packet, manager_count=scheduled_count,
                        scheduled=tsm_result is not None if run_tsm else scheduled,
                        recognizer=recognizer, mirror_preview=mirror_preview,
                        flow_enabled=run_flow,
                    )
                    cv2.imshow('Exercise Monitor - Main', preview)
                    if flow_dashboard is not None:
                        flow_view = flow_dashboard.render(
                            packet, obs, motion, mirror_preview=mirror_preview
                        )
                        cv2.imshow('Exercise Monitor - Optical Flow',
                                   cv2.resize(flow_view, (480, 765)))
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    if key == ord('r') and tracker is not None:
                        tracker.reset_reference()
                        print('Flow reference requested: next frame will start a new tracking epoch')

                if args.max_frames > 0 and packet.frame_id + 1 >= args.max_frames:
                    break
    except KeyboardInterrupt:
        print('Interrupted by user')
    finally:
        if tsm_logger is not None:
            tsm_logger.close()
        if motion_logger is not None:
            motion_logger.close()
        cv2.destroyAllWindows()

    print(f'Finished: selected {scheduled_count} TSM frame(s)')
    if run_dir is not None:
        if run_tsm:
            print('TSM log:', run_dir / 'tsm_inference.csv')
        if run_flow:
            print('Flow log:', run_dir / 'motion_summary.csv')


if __name__ == '__main__':
    main()
