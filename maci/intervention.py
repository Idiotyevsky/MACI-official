"""Online modality-conflict-aware causal intervention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .adapters import VLMAdapter
from .features import extract_feature
from .probe import ConflictProbe


@dataclass
class MACIResult:
    text: str
    conflict_probability: float
    intervened: bool
    threshold: float


class MACI:
    """Detect conflict using resisting heads and suppress driving heads if needed."""

    def __init__(
        self,
        adapter: VLMAdapter,
        probe: ConflictProbe,
        driving_heads: Sequence[tuple[int, int]],
        resisting_heads: Sequence[tuple[int, int]],
        *,
        activation_scale: float = 0.0,
        threshold: float | None = None,
    ):
        if not driving_heads or not resisting_heads:
            raise ValueError("MACI requires non-empty driving and resisting head sets")
        self.adapter = adapter
        self.probe = probe
        self.driving_heads = list(driving_heads)
        self.resisting_heads = list(resisting_heads)
        self.activation_scale = float(activation_scale)
        self.threshold = float(probe.threshold if threshold is None else threshold)

    def conflict_probability(self, image: Any, question: str) -> float:
        feature = extract_feature(
            self.adapter,
            image,
            question,
            self.resisting_heads,
            aggregation=self.probe.aggregation,
        )
        return self.probe.predict_proba(feature)

    def generate(
        self, image: Any, question: str, *, max_new_tokens: int = 64, **kwargs
    ) -> MACIResult:
        probability = self.conflict_probability(image, question)
        intervene = probability >= self.threshold
        inputs = self.adapter.build_inputs(image, question)
        if intervene:
            with self.adapter.suppress_heads(self.driving_heads, scale=self.activation_scale):
                text = self.adapter.generate(inputs, max_new_tokens=max_new_tokens, **kwargs)
        else:
            text = self.adapter.generate(inputs, max_new_tokens=max_new_tokens, **kwargs)
        return MACIResult(text, probability, intervene, self.threshold)
