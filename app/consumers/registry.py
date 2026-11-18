"""Load consumer plugins from trusted local config (no task-specific branches)."""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Mapping

from core.module_registry import _get_nested


def configured_consumers(
    cfg: Mapping[str, Any], *, run_dir: Path,
    enabled_modules: set[str], no_display: bool = False,
):
    result = []
    names = set()
    try:
        for spec in cfg.get('consumers', []):
            name = spec['name']
            if name in names:
                raise ValueError(f'Duplicate consumer name: {name}')
            names.add(name)
            if not spec.get('enabled', True):
                continue
            if no_display and spec.get('display_only', False):
                continue
            if not set(spec.get('requires_modules', [])).issubset(enabled_modules):
                continue
            kwargs = {'run_dir': run_dir}
            kwargs.update({key: _get_nested(cfg, path)
                           for key, path in spec.get('params_from', {}).items()})
            kwargs.update(spec.get('params', {}))
            module_path, separator, class_name = spec['class'].partition(':')
            if not separator or not module_path or not class_name:
                raise ValueError(f'Invalid consumer class: {spec["class"]!r}')
            cls = getattr(importlib.import_module(module_path), class_name)
            instance = cls(**kwargs)
            if not callable(getattr(instance, 'process', None)):
                raise TypeError(f'{spec["class"]} needs process(context)')
            result.append((name, instance))
        return result
    except BaseException:
        for _, consumer in reversed(result):
            close = getattr(consumer, 'close', None)
            if callable(close):
                close()
        raise
