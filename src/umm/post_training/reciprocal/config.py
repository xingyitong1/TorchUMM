from dataclasses import dataclass
import json
import os
from pathlib import Path


def load_config(path):
    """Standalone YAML/JSON loader; TorchUMM CLI overrides arrive resolved."""
    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".json":
            config = json.load(stream)
        elif path.suffix in (".yaml", ".yml"):
            import yaml
            config = yaml.safe_load(stream)
        else:
            raise ValueError(f"Unsupported config format: {path}")
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {path}")

    def expand(value):
        if isinstance(value, str):
            return os.path.expandvars(value)
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value

    return expand(config)


@dataclass
class MethodConfig:
    enabled: bool = True  # False preserves native BAGEL sampling and CE/MSE forward.
    # Explicit zero-based block-output indices, from RepFlow Appendix C.2.
    target_layers: tuple[int, ...] = (5, 12, 19, 26)
    mask_ratio: float = 0.75
    predictor_width: int = 384
    predictor_depth: int = 10
    predictor_heads: int = 12
    freeze_generation_encoder: bool = True
    semantic_offset: float = 0.0
    timestep_shift: float = 1.0
    time_distribution: str = "logit_normal"
    semantic_loss_weight: float = 1.0
    image_loss_weight: float = 1.0
    g2u_loss_weight: float = 1.0
    ce_loss_weight: float = 1.0
    attention_backend: str = "flex"

    def __post_init__(self):
        self.target_layers = tuple(self.target_layers)
        if not self.target_layers or len(set(self.target_layers)) != len(self.target_layers) or min(self.target_layers) < 0:
            raise ValueError("target_layers must contain distinct, non-negative block indices")
        if not 0 < self.mask_ratio < 1:
            raise ValueError("mask_ratio must be in (0, 1)")
        if self.attention_backend not in ("flex", "sdpa"):
            raise ValueError("attention_backend must be flex or sdpa")
        if self.time_distribution not in ("logit_normal", "uniform"):
            raise ValueError("time_distribution must be logit_normal or uniform")
        if any(w < 0 for w in (self.semantic_loss_weight, self.image_loss_weight, self.g2u_loss_weight, self.ce_loss_weight)):
            raise ValueError("Loss weights must be non-negative")
