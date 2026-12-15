"""Canonical MobileNetV2 with 10 causal online TSM blocks.

Parameter names/layout exactly match the original mobilenet_v2_tsm.py.
Only functional addition: temporal_mode='no_shift' allows a controlled ablation
without monkey-patching forward(). Do not change feature order or shift list.
"""
from __future__ import annotations
import math
from torch import nn
import torch


def conv_bn(inp, oup, stride):
    return nn.Sequential(nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(oup), nn.ReLU6(inplace=True))


def conv_1x1_bn(inp, oup):
    return nn.Sequential(nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                         nn.BatchNorm2d(oup), nn.ReLU6(inplace=True))


def make_divisible(x, divisible_by=8):
    return int(math.ceil(x / divisible_by) * divisible_by)


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        assert stride in (1, 2)
        self.stride = stride
        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = stride == 1 and inp == oup
        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        return x + self.conv(x) if self.use_res_connect else self.conv(x)


class InvertedResidualWithShift(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        assert stride in (1, 2) and expand_ratio > 1
        self.stride = stride
        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = stride == 1 and inp == oup
        assert self.use_res_connect
        self.conv = nn.Sequential(
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup),
        )

    def forward(self, x, shift_buffer):
        c = x.size(1)
        x1, x2 = x[:, :c // 8], x[:, c // 8:]
        return x + self.conv(torch.cat((shift_buffer, x2), dim=1)), x1


class MobileNetV2(nn.Module):
    SHIFT_BLOCKS = (2, 4, 5, 7, 8, 9, 11, 12, 14, 15)

    def __init__(self, n_class=1000, input_size=224, width_mult=1., temporal_mode='tsm'):
        super().__init__()
        assert input_size % 32 == 0
        if temporal_mode not in ('tsm', 'no_shift'):
            raise ValueError(f'Unsupported temporal_mode {temporal_mode}')
        self.temporal_mode = temporal_mode
        input_channel = 32
        last_channel = 1280
        setting = ((1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2),
                   (6, 64, 4, 2), (6, 96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1))
        self.last_channel = make_divisible(last_channel * width_mult) if width_mult > 1.0 else last_channel
        features = [conv_bn(3, input_channel, 2)]
        global_idx = 0
        for t, c, n, s in setting:
            output_channel = make_divisible(c * width_mult) if t > 1 else c
            for i in range(n):
                kind = InvertedResidualWithShift if global_idx in self.SHIFT_BLOCKS else InvertedResidual
                features.append(kind(input_channel, output_channel, s if i == 0 else 1, expand_ratio=t))
                global_idx += 1
                input_channel = output_channel
        features.append(conv_1x1_bn(input_channel, self.last_channel))
        self.features = nn.ModuleList(features)
        self.classifier = nn.Linear(self.last_channel, n_class)
        self._initialize_weights()

    def forward(self, x, *shift_buffer):
        shift_idx, out_buffer = 0, []
        for layer in self.features:
            if isinstance(layer, InvertedResidualWithShift):
                if self.temporal_mode == 'tsm':
                    if shift_idx >= len(shift_buffer):
                        raise ValueError('Missing online shift buffer')
                    x, new_buffer = layer(x, shift_buffer[shift_idx])
                    shift_idx += 1
                    out_buffer.append(new_buffer)
                else:
                    # Same stored convolution weights, CURRENT channels (no past frame).
                    x = x + layer.conv(x)
            else:
                x = layer(x)
        x = x.mean(3).mean(2)
        logits = self.classifier(x)
        return (logits, *out_buffer)

    def _initialize_weights(self):
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                n = layer.kernel_size[0] * layer.kernel_size[1] * layer.out_channels
                layer.weight.data.normal_(0, math.sqrt(2. / n))
                if layer.bias is not None:
                    layer.bias.data.zero_()
            elif isinstance(layer, nn.BatchNorm2d):
                layer.weight.data.fill_(1)
                layer.bias.data.zero_()
            elif isinstance(layer, nn.Linear):
                layer.weight.data.normal_(0, 0.01)
                layer.bias.data.zero_()
