"""Portable artifacts shared by head discovery, probe training, and inference."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True, order=True)
class HeadScore:
    layer: int
    head: int
    importance: float

    @property
    def name(self) -> str:
        return f"L{self.layer}_H{self.head}"


@dataclass
class HeadSet:
    """Signed head-importance artifact.

    Positive importance means hallucination-driving; negative importance means
    hallucination-resisting, matching Eq. (2) in the paper.
    """

    scores: list[HeadScore]
    model_family: str = "unknown"
    model_name: str = "unknown"
    prototype_size: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def driving(self) -> list[HeadScore]:
        return sorted((x for x in self.scores if x.importance > 0), key=lambda x: -x.importance)

    @property
    def resisting(self) -> list[HeadScore]:
        return sorted((x for x in self.scores if x.importance < 0), key=lambda x: x.importance)

    def select(
        self, k_driving: int, k_resisting: int
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        driving = [(x.layer, x.head) for x in self.driving[:k_driving]]
        resisting = [(x.layer, x.head) for x in self.resisting[:k_resisting]]
        return driving, resisting

    def save(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "sign_convention": "positive=driving, negative=resisting",
            "model_family": self.model_family,
            "model_name": self.model_name,
            "prototype_size": self.prototype_size,
            "metadata": self.metadata,
            "scores": [asdict(x) for x in self.scores],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "HeadSet":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            scores=[HeadScore(**x) for x in data["scores"]],
            model_family=data.get("model_family", "unknown"),
            model_name=data.get("model_name", "unknown"),
            prototype_size=int(data.get("prototype_size", 0)),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_sample_files(
        cls,
        files: Iterable[str | Path],
        *,
        model_family: str = "unknown",
        model_name: str = "unknown",
    ) -> "HeadSet":
        """Import legacy ``sample_*.json`` importance outputs."""
        values: dict[tuple[int, int], list[float]] = {}
        count = 0
        for path in files:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            scores = data.get("importance_scores", {})
            if not scores:
                continue
            count += 1
            for name, value in scores.items():
                layer, head = name.removeprefix("L").split("_H")
                values.setdefault((int(layer), int(head)), []).append(float(value))
        if not values:
            raise ValueError("No importance_scores found")
        averaged = [
            HeadScore(layer, head, sum(xs) / len(xs)) for (layer, head), xs in values.items()
        ]
        return cls(averaged, model_family, model_name, count, {"source": "legacy_sample_json"})


@dataclass
class ProbeArtifact:
    """Serializable metadata for a fitted conflict probe."""

    head_names: list[str]
    threshold: float
    aggregation: str = "mean"
    metrics: dict[str, float] = field(default_factory=dict)
    model_family: str = "unknown"
