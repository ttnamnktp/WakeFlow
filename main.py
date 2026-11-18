import argparse
from pathlib import Path

import yaml

from app.pipeline_runner import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source")
    parser.add_argument("--tsm-dir")
    parser.add_argument("--checkpoint")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    with Path(args.config).open() as f:
        cfg = yaml.safe_load(f)

    source = cfg["video"]["source"]
    if args.source is not None:
        source = (
            int(args.source)
            if args.source.isdecimal()
            else args.source
        )

    run_pipeline(args, cfg, source)


if __name__ == "__main__":
    main()