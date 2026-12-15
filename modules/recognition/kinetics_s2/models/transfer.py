"""Transfer 2D torchvision MobileNetV2 feature weights into Online-TSM MobileNetV2.

Transfer only matching Conv2d and BatchNorm2d layers, in execution order.
The 10 shift blocks change the forward behavior, but NOT parameter tensor shapes.
This module never touches the classifier or the user-owned model source file.
"""
from __future__ import annotations

import torch
from torch import nn


def _ordered_feature_layers(features: nn.Module):
    # Conv2d / BN2d are leaf modules; ReLU6 has no trainable state.
    return [m for m in features.modules() if type(m) in (nn.Conv2d, nn.BatchNorm2d)]


def transfer_imagenet_features(tsm_model: nn.Module, torchvision_model: nn.Module) -> dict:
    """Copy complete ImageNet feature weights with architectural validation.

    Both models must use standard MobileNetV2 width_mult=1.0, input=224.
    Returns a report; raises on *any* mismatch rather than silently skipping.
    """
    source = _ordered_feature_layers(torchvision_model.features)
    target = _ordered_feature_layers(tsm_model.features)
    if len(source) != len(target):
        raise RuntimeError(
            f"Feature block count mismatch: torchvision={len(source)}, TSM={len(target)}"
        )

    conv_count = bn_count = tensor_count = 0
    with torch.no_grad():
        for index, (src, dst) in enumerate(zip(source, target)):
            if type(src) is not type(dst):
                raise RuntimeError(
                    f"Feature block #{index} mismatch: {type(src).__name__} vs {type(dst).__name__}"
                )
            if isinstance(src, nn.Conv2d):
                signature = lambda m: (m.in_channels, m.out_channels, m.kernel_size,
                                       m.stride, m.padding, m.dilation, m.groups,
                                       m.bias is not None)
                if signature(src) != signature(dst):
                    raise RuntimeError(f"Conv2d #{index} has different architecture")
                conv_count += 1
            else:
                if src.num_features != dst.num_features or src.eps != dst.eps:
                    raise RuntimeError(f"BatchNorm2d #{index} architecture mismatch")
                bn_count += 1

            src_state = src.state_dict()
            dst_state = dst.state_dict()
            if src_state.keys() != dst_state.keys():
                raise RuntimeError(f"Feature layer #{index}: state keys differ")
            for key in src_state:
                if src_state[key].shape != dst_state[key].shape:
                    raise RuntimeError(f"Feature layer #{index} {key}: tensor shape differs")
                tensor_count += 1
            dst.load_state_dict(src_state, strict=True)

    # The canonical width-1.0 MobileNetV2 uses exactly 52 Conv and 52 BN layers.
    # Verifying nonzero counts is sufficient here because all layers are checked above.
    if conv_count < 10 or bn_count < 10:
        raise RuntimeError(f"Unexpectedly few layers: conv={conv_count}, bn={bn_count}")
    return {"convs": conv_count, "batchnorms": bn_count, "tensors": tensor_count}


def verify_no_shift_equivalence(tsm_model: nn.Module, torchvision_model: nn.Module,
                                tolerance: float = 3e-5) -> float:
    """Check that transferred features exactly reproduce torchvision in no-shift mode.

    This is a ONE-OFF transfer diagnostic, not a training step. It does not
    modify the original TSM model or train weights.
    """
    tsm_model.eval()
    torchvision_model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        baseline = torchvision_model.features(x)
        current = x
        for layer in tsm_model.features:
            if type(layer).__name__ == "InvertedResidualWithShift":
                current = current + layer.conv(current)
            else:
                current = layer(current)
        error = (baseline - current).abs().max().item()
    if error > tolerance:
        raise RuntimeError(f"ImageNet -> TSM transfer verification failed, max_abs_diff={error:.6g}")
    return error
