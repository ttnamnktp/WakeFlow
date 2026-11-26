"""Single entrypoint for the config-driven Exercise Monitor pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from app.pipeline_runner import run_pipeline
from core.video_source import VideoSourceError


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--source', help='Camera index or video filename')
    parser.add_argument('--tsm-dir', help='Directory containing mobilenet_v2_tsm.py')
    parser.add_argument('--checkpoint', help='Trained Online TSM checkpoint')
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--max-frames', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    with Path(args.config).open('r', encoding='utf-8') as fp:
        cfg = yaml.safe_load(fp)
    # CLI overrides are applied to config at the entrypoint; the runner remains
    # independent of concrete feature module constructors and their settings.
    if args.tsm_dir is not None:
        cfg['recognition']['tsm_dir'] = args.tsm_dir
    if args.checkpoint is not None:
        cfg['recognition']['checkpoint'] = args.checkpoint

    source = cfg['video']['source']
    if args.source is not None:
        source = int(args.source) if args.source.isdecimal() else args.source
    try:
        return run_pipeline(args, cfg, source)
    except VideoSourceError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == '__main__':
    main()
