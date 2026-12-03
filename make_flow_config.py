"""Generate a comparison config without changing the existing configuration."""
import argparse
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='config.yaml')
    parser.add_argument('--output', default='config_flow_comparison.yaml')
    parser.add_argument('--use-tsm', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    base_path, output_path = Path(args.base), Path(args.output)
    if output_path.exists():
        raise SystemExit(f'Output already exists; choose a different --output: {output_path}')
    cfg = yaml.safe_load(base_path.read_text(encoding='utf-8'))
    addon = yaml.safe_load((root / 'config_directional_demo.yaml').read_text(encoding='utf-8'))
    features = cfg.setdefault('feature_pipeline', {}).setdefault('modules', [])
    reasoners = cfg.setdefault('reasoning_pipeline', {}).setdefault('modules', [])
    consumers = cfg.setdefault('consumers', [])
    for existing, new in [(features, addon['feature_pipeline']['modules']),
                          (reasoners, addon['reasoning_pipeline']['modules']),
                          (consumers, addon['consumers'])]:
        names = {item['name'] for item in existing}
        for item in new:
            if item['name'] in names:
                raise SystemExit(f'Duplicate plugin: {item["name"]}. Edit the existing entry instead.')
            existing.append(item)
            names.add(item['name'])
    if args.use_tsm:
        tsm = next((item for item in features if item['name'] == 'tsm'), None)
        if tsm is None:
            raise SystemExit('The base config has no tsm module.')
        tsm['enabled'] = True
        added_reasoner = next(item for item in reasoners if item['name'] == 'directional_counter')
        added_reasoner['params']['require_action'] = True
    output_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    print(f'Created {output_path}. Existing configuration was not modified.')
    print('Check the ROI and axis before evaluating real exercise videos.')


if __name__ == '__main__':
    main()
