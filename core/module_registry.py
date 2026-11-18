"""Configuration-driven loading of trusted local Stage-2 plugins.

Config example:
  name: tsm
  class: modules.recognition.tsm_adapter:TSMAdapter
  config_section: recognition
  target_fps_from: scheduling.tsm_target_fps

Nothing in this loader knows about TSM, optical flow, or pose.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Mapping

from core.module_interface import FeatureModule


def _get_nested(cfg: Mapping[str, Any], dotted_key: str) -> Any:
    value: Any = cfg
    for key in dotted_key.split('.'):
        value = value[key]
    return value


def load_module(spec: Mapping[str, Any], cfg: Mapping[str, Any],
                overrides: Mapping[str, Any] | None = None) -> FeatureModule:
    path = spec['class']
    module_name, colon, class_name = path.partition(':')
    if not colon or not module_name or not class_name:
        raise ValueError(f'Expected package.module:ClassName, got {path!r}')
    kwargs = {}
    if 'config_section' in spec:
        kwargs.update(_get_nested(cfg, spec['config_section']))
    kwargs.update(spec.get('params', {}))
    kwargs.update(overrides or {})
    cls = getattr(importlib.import_module(module_name), class_name)
    instance = cls(**kwargs)
    if not callable(getattr(instance, 'process', None)):
        raise TypeError(f'{path} does not implement process(frame)')
    return instance


def target_fps_for(spec: Mapping[str, Any], cfg: Mapping[str, Any]) -> float | None:
    fps = _get_nested(cfg, spec['target_fps_from']) if 'target_fps_from' in spec \
        else spec.get('target_fps')
    if fps is None:
        return None
    fps = float(fps)
    if fps <= 0:
        raise ValueError('target_fps must be > 0 or null')
    return fps


def configured_modules(cfg: Mapping[str, Any],
                       selected: set[str] | None = None,
                       overrides: Mapping[str, Mapping[str, Any]] | None = None):
    """Load enabled feature plugins; selected explicitly bypasses enabled flags.

    A selected set is intended only for backward-compatible CLI modes.
    For --mode pipeline, selected=None applies enabled flags from config.
    """
    from core.pipeline import RegisteredModule, TimeScheduler

    specs = cfg.get('feature_pipeline', {}).get('modules', [])
    names = [spec['name'] for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError('Configured module names must be unique')
    if selected is not None and not selected.issubset(set(names)):
        raise ValueError(f'Unknown module(s): {selected - set(names)}')

    out = []
    for spec in specs:
        name = spec['name']
        if selected is None and not spec.get('enabled', True):
            continue
        if selected is not None and name not in selected:
            continue
        out.append(RegisteredModule(
            name=name,
            module=load_module(spec, cfg, (overrides or {}).get(name)),
            scheduler=TimeScheduler(target_fps_for(spec, cfg)),
        ))
    return out
