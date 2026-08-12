from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    family: str
    name_or_path: str
    dtype: str = "bfloat16"
    device_map: str = "auto"
    trust_remote_code: bool = False


@dataclass
class MACIConfig:
    model: ModelConfig
    k_driving: int
    k_resisting: int = 40
    threshold: float | None = None
    activation_scale: float = 0.0

    @classmethod
    def load(cls, path: str | Path) -> "MACIConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(model=ModelConfig(**data.pop("model")), **data)
