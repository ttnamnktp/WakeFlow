"""Strictly adapt official 2019 Kinetics-400 TSM MobileNetV2 feature weights.

OFFLINE pretrained TSM uses bidirectional temporal shifts. This project has a
causal/online shift implementation. We copy exactly the trained convolution and
BatchNorm tensors, but the forward temporal operator IS NOT equivalent.

E5: copied Kinetics features + online causal shifts.
E6: identical copied features, shifts disabled (removal ablation).
Neither experiment is a separately pretrained causal/no-shift Kinetics model.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import torch
from torch import nn


def _official_key(key: str) -> str | None:
    # Official checkpoint uses TSN + DataParallel namespace; some versions omit
    # the DataParallel prefix. Both are supported, but no arbitrary fuzzy matching.
    if key.startswith('module.'):
        key = key[len('module.'):]
    if key.startswith('base_model.'):
        key = key[len('base_model.'):]
    if not key.startswith('features.'):
        return None  # Discard 400-way classification head and TSN metadata.
    # Official offline TSM wraps the pointwise conv at residual block 0 in a
    # parameter-free TemporalShift(net=Conv2d) module. Causal Online TSM has
    # the same conv tensor directly, with temporal shifts handled in forward().
    return key[len('features.'):].replace('.conv.0.net.', '.conv.0.')


def load_kinetics_features(model: nn.Module, checkpoint: Path) -> dict:
    """Copy ALL pretrained feature tensors; fail on missing/mismatched layers.

    Never silently fall back to random weights or allow strict=False to hide
    differences. Only absent legacy BN num_batches_tracked buffers are allowed.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    try:
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f'Cannot safely read {checkpoint}: {exc}. Only load the trusted '
            'official checkpoint; do not set weights_only=False for unknown files.'
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError('Unexpected checkpoint layout: expected a dictionary')
    state = payload.get('state_dict', payload)
    if not isinstance(state, dict):
        raise ValueError('Checkpoint state_dict is not a dictionary')

    converted: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if not isinstance(key, str):
            continue
        mapped = _official_key(key)
        if mapped is None:
            continue
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f'Feature entry {key!r} is not a tensor')
        if mapped in converted:
            raise ValueError(f'Key collision when stripping official prefixes: {mapped}')
        converted[mapped] = tensor

    target = model.features.state_dict()
    extra = sorted(set(converted) - set(target))
    missing = sorted(set(target) - set(converted))
    # Some 2019 PyTorch checkpoints omit BN counters; counters have no bearing
    # on inference and can be preserved at the local default, explicitly.
    missing_legacy_bn = [k for k in missing if k.endswith('num_batches_tracked')]
    missing_hard = [k for k in missing if k not in missing_legacy_bn]
    if extra or missing_hard:
        raise ValueError(
            'Kinetics pretrained feature architecture incompatible. '
            f'Unknown keys ({len(extra)}): {extra[:8]}; '
            f'missing keys ({len(missing_hard)}): {missing_hard[:8]}. '
            'Do not train from partial/random weights.'
        )
    wrong_shapes = [(k, tuple(converted[k].shape), tuple(target[k].shape))
                    for k in converted if k in target and converted[k].shape != target[k].shape]
    if wrong_shapes:
        raise ValueError(f'Kinetics feature tensor shape mismatch: {wrong_shapes[:8]}')

    final_state = dict(converted)
    for k in missing_legacy_bn:
        final_state[k] = target[k]
    model.features.load_state_dict(final_state, strict=True)
    conv = sum(isinstance(m, nn.Conv2d) for m in model.features.modules())
    bn = sum(isinstance(m, nn.BatchNorm2d) for m in model.features.modules())
    if (conv, bn) != (52, 52):
        raise RuntimeError(f'Expected MobileNetV2 with 52 conv / 52 BN, got {(conv, bn)}')
    sha = hashlib.sha256()
    with checkpoint.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(chunk)
    return dict(feature_tensors=len(converted), missing_legacy_bn_counters=len(missing_legacy_bn),
                conv_layers=conv, bn_layers=bn, checkpoint_sha256=sha.hexdigest(),
                source='official Kinetics-400 offline bidirectional TSM MobileNetV2',
                adaptation='copied features; online causal shift is NOT mathematically equivalent')
