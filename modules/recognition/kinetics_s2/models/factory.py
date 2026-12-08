"""Create a model for E1–E4 and strictly load old/new checkpoints."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .online_tsm import MobileNetV2
from .transfer import transfer_imagenet_features, verify_no_shift_equivalence
from .kinetics import load_kinetics_features
from ..config import CACHE_SHAPES, CLASS_NAMES


class Image2D(nn.Module):
    """Keys remain `features.*` / `classifier.*` (legacy E3 compatible)."""
    def __init__(self, pretrained: bool, n_classes=3):
        super().__init__()
        source = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = source.features
        self.classifier = nn.Linear(1280, n_classes)
        self.last_channel = 1280

    def forward(self, x):
        vec = self.features(x).mean(dim=(2, 3))
        return (self.classifier(vec),)


def create_head(in_dim: int, classes: int, kind: str, hidden: int = 64, dropout: float = .3):
    if kind == 'linear':
        return nn.Linear(in_dim, classes)
    if kind == 'mlp':
        return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(p=dropout), nn.Linear(hidden, classes))
    raise ValueError(f'Unknown head {kind}')


def head_from_state(state: dict, in_dim: int):
    if 'classifier.weight' in state:
        w = state['classifier.weight']
        if w.ndim != 2 or w.shape[1] != in_dim:
            raise ValueError('Invalid linear head')
        return 'linear', int(w.shape[0]), 0
    if 'classifier.0.weight' in state and 'classifier.3.weight' in state:
        w0, w3 = state['classifier.0.weight'], state['classifier.3.weight']
        if w0.ndim != 2 or w3.ndim != 2 or w0.shape[1] != in_dim or w3.shape[1] != w0.shape[0]:
            raise ValueError('Invalid MLP head')
        return 'mlp', int(w3.shape[0]), int(w0.shape[0])
    raise ValueError('Unknown checkpoint classifier keys')


def make_experiment_model(backbone: str, head: str, jester_pretrained: Path | None = None,
                          verify_transfer: bool = False,
                          kinetics_pretrained: Path | None = None):
    """Pretrained frozen backbone, new head; only head parameters need gradients."""
    if backbone in ('jester_tsm', 'jester_no_shift'):
        if jester_pretrained is None or not Path(jester_pretrained).expanduser().is_file():
            raise FileNotFoundError('Set jester_pretrained in config.json or --jester-pretrained')
        mode = 'tsm' if backbone == 'jester_tsm' else 'no_shift'
        model = MobileNetV2(n_class=27, temporal_mode=mode)
        data = torch.load(Path(jester_pretrained).expanduser(), map_location='cpu', weights_only=True)
        state = data.get('state_dict', data) if isinstance(data, dict) else data
        model.load_state_dict(state, strict=True)
    elif backbone in ('kinetics_tsm', 'kinetics_no_shift'):
        if kinetics_pretrained is None or not Path(kinetics_pretrained).expanduser().is_file():
            raise FileNotFoundError("Kinetics checkpoint missing: pass --kinetics-pretrained")
        mode = "tsm" if backbone == "kinetics_tsm" else "no_shift"
        model = MobileNetV2(n_class=400, temporal_mode=mode)
        report = load_kinetics_features(model, Path(kinetics_pretrained).expanduser())
        if verify_transfer:
            print(f"Kinetics -> Online TSM conversion verified: {report}", flush=True)
    elif backbone == 'imagenet_2d':
        model = Image2D(pretrained=True)
    elif backbone == 'imagenet_tsm':
        model = MobileNetV2(n_class=3, temporal_mode='tsm')
        source = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        transfer_imagenet_features(model, source)
        if verify_transfer:
            err = verify_no_shift_equivalence(model, source)
            print(f'ImageNet -> TSM transfer check max abs difference: {err:.3g}', flush=True)
        del source
    else:
        raise ValueError(f'Unknown backbone variant {backbone}')
    model.classifier = create_head(model.last_channel, len(CLASS_NAMES), head)
    model.features.requires_grad_(False)
    return model.eval()


@dataclass
class Loaded:
    model: nn.Module
    classes: list[str]
    last_k: int
    num_frames: int
    backbone: str
    head: str
    metadata: dict


def load_checkpoint(path: Path, device: torch.device) -> Loaded:
    """Load historical E1–E4 or newly trained compatible checkpoints, strictly."""
    path = Path(path).expanduser()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('Not a classify-module checkpoint (missing model state)')
    state = checkpoint['model']
    arch = checkpoint.get('architecture', 'online_tsm_mobilenetv2')
    if arch == 'torchvision_mobilenet_v2_2d':
        model = Image2D(pretrained=False)
        backbone = 'imagenet_2d'
    elif arch == 'online_tsm_mobilenetv2':
        mode = checkpoint.get('temporal_mode', 'tsm')
        if mode not in ('tsm', 'no_shift'):
            raise ValueError(f'Unknown temporal_mode: {mode}')
        model = MobileNetV2(n_class=3, temporal_mode=mode)
        if checkpoint.get("pretrained") == "kinetics400_offline_tsm":
            backbone = "kinetics_no_shift" if mode == "no_shift" else "kinetics_tsm"
        else:
            backbone = 'no_shift' if mode == 'no_shift' else 'tsm'
    else:
        raise ValueError(f'Unsupported architecture {arch!r}')
    head, n_classes, hidden = head_from_state(state, model.last_channel)
    dropout = float(checkpoint.get('dropout', .3))
    model.classifier = create_head(model.last_channel, n_classes, head, hidden or 64, dropout)
    model.load_state_dict(state, strict=True)
    classes = list(checkpoint.get('classes', CLASS_NAMES))
    if len(classes) != n_classes:
        raise ValueError('Checkpoint classes mismatch classifier dimensions')
    num_frames = int(checkpoint.get('num_frames', 16))
    last_k = int(checkpoint.get('last_k', 8))
    if not 1 <= last_k <= num_frames:
        raise ValueError('Invalid last_k/num_frames in checkpoint')
    model.features.requires_grad_(False)
    model = model.to(device).eval()
    return Loaded(model, classes, last_k, num_frames, backbone, head, checkpoint)


def fresh_cache(batch: int, device: torch.device, dtype: torch.dtype = torch.float32):
    return [torch.zeros((batch, *shape), device=device, dtype=dtype) for shape in CACHE_SHAPES]


def forward_clip(model: nn.Module, clips: torch.Tensor, last_k: int, frame_chunk: int = 8):
    """[B,T,C,H,W] -> [B,num_classes]. Average LAST_K logits, never probabilities."""
    b, t, c, h, w = clips.shape
    if not 1 <= last_k <= t or frame_chunk < 1:
        raise ValueError('Expected 1 <= last_k <= T and frame_chunk >= 1')
    if isinstance(model, Image2D):
        # Freeze backbone => chunked feature extraction without storing its activations.
        frames = clips.reshape(b * t, c, h, w)
        feats = []
        with torch.no_grad():
            for start in range(0, b * t, frame_chunk):
                z = model.features(frames[start:start + frame_chunk]).mean(dim=(2, 3))
                feats.append(z)
        vec = torch.cat(feats, dim=0).reshape(b, t, model.last_channel)
        logits = model.classifier(vec[:, -last_k:].reshape(b * last_k, model.last_channel))
        return logits.reshape(b, last_k, -1).mean(dim=1)
    cache = fresh_cache(b, clips.device, clips.dtype) if model.temporal_mode == 'tsm' else []
    collected = []
    for i in range(t):
        logit, *cache = model(clips[:, i], *cache)
        collected.append(logit)
    return torch.stack(collected[-last_k:], dim=0).mean(dim=0)
