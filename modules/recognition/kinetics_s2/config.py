"""Single source of truth for experiments E1–E4 and dataset class IDs."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json

CLASS_TO_ID = {"BodyWeightSquats": 0, "PushUps": 1, "Idle": 2}
CLASS_NAMES = ("Squat", "Push-up", "Idle")
ID_TO_CLASS = {i: name for name, i in CLASS_TO_ID.items()}
CACHE_SHAPES = (
    (3, 56, 56), (4, 28, 28), (4, 28, 28),
    (8, 14, 14), (8, 14, 14), (8, 14, 14),
    (12, 14, 14), (12, 14, 14), (20, 7, 7), (20, 7, 7),
)

@dataclass(frozen=True)
class Experiment:
    backbone: str
    head: str
    last_k: int
    description: str

# Four historical frozen-backbone MLP experiments (16-frame logit average).
EXPERIMENTS = {
    "e1": Experiment("jester_tsm", "mlp", 16, "Jester TSM + MLP (avg16)"),
    "e2": Experiment("jester_no_shift", "mlp", 16, "Jester, shifts disabled + MLP"),
    "e3": Experiment("imagenet_2d", "mlp", 16, "ImageNet 2D MobileNetV2 + MLP"),
    "e4": Experiment("imagenet_tsm", "mlp", 16, "ImageNet features transferred into TSM + MLP"),
    "e5": Experiment("kinetics_tsm", "mlp", 16, "Kinetics-400 offline TSM weights adapted to causal Online TSM + MLP"),
    "e6": Experiment("kinetics_no_shift", "mlp", 16, "Same Kinetics-400 TSM-pretrained weights, temporal shifts disabled + MLP"),
}

DEFAULT_PATHS = {
    "ucf_root": "~/Downloads/UCF-101",
    "humols_root": "~/Downloads/HuMoLs",
    "active_idle_root": None,
    "jester_pretrained": None,
    "kinetics_pretrained": None,
}


def load_paths(config_file: str | Path) -> dict[str, Path | None]:
    config_file = Path(config_file).expanduser()
    payload = json.loads(config_file.read_text()) if config_file.is_file() else {}
    if not isinstance(payload, dict) or set(payload) - set(DEFAULT_PATHS):
        raise ValueError(f"Config must contain only these keys: {sorted(DEFAULT_PATHS)}")
    result = DEFAULT_PATHS | payload
    return {key: Path(value).expanduser() if value else None for key, value in result.items()}
