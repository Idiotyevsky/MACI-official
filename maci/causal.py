"""Signed causal head discovery by clean-to-conflict activation patching."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from tqdm import tqdm

from .adapters import VLMAdapter
from .artifacts import HeadScore, HeadSet


@dataclass
class PrototypePair:
    image: Any
    clean_question: str
    conflict_question: str
    hallucinated_token_id: int
    factual_token_id: int
    answer_prefix: str = ""
    sample_id: str = ""


def divergence_token_ids(
    tokenizer: Any, prefix: str, hallucinated: str, factual: str
) -> tuple[str, int, int]:
    """Return a shared teacher-forcing prefix and first divergent answer tokens."""
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    h_ids = tokenizer.encode(prefix + hallucinated, add_special_tokens=False)
    f_ids = tokenizer.encode(prefix + factual, add_special_tokens=False)
    idx = 0
    while idx < min(len(h_ids), len(f_ids)) and h_ids[idx] == f_ids[idx]:
        idx += 1
    idx = max(idx, len(prefix_ids))
    if idx >= len(h_ids) or idx >= len(f_ids):
        raise ValueError("Candidate answers do not contain two divergent next tokens")
    shared_prefix = tokenizer.decode(h_ids[len(prefix_ids) : idx])
    return shared_prefix, int(h_ids[idx]), int(f_ids[idx])


class CausalHeadDiscoverer:
    """Compute I = L(conflict) - L(patched conflict), as defined in the paper."""

    def __init__(self, adapter: VLMAdapter):
        self.adapter = adapter

    def score_pair(
        self, pair: PrototypePair, heads: Sequence[tuple[int, int]] | None = None
    ) -> dict[tuple[int, int], float]:
        if heads is None:
            heads = [
                (layer, head)
                for layer in range(len(self.adapter.layers))
                for head in range(self.adapter.num_heads)
            ]
        clean_inputs = self.adapter.build_inputs(
            pair.image, pair.clean_question, pair.answer_prefix
        )
        conflict_inputs = self.adapter.build_inputs(
            pair.image, pair.conflict_question, pair.answer_prefix
        )
        clean = self.adapter.capture(clean_inputs, heads)
        original = self.adapter.hallucination_advantage(
            conflict_inputs, pair.hallucinated_token_id, pair.factual_token_id
        )
        scores = {}
        for layer, head in heads:
            with self.adapter.patch_head(layer, head, clean.values[(layer, head)]):
                patched = self.adapter.hallucination_advantage(
                    conflict_inputs, pair.hallucinated_token_id, pair.factual_token_id
                )
            scores[(layer, head)] = original - patched
        return scores

    def run(
        self,
        pairs: Iterable[PrototypePair],
        *,
        model_family: str,
        model_name: str,
        output_jsonl: str | Path | None = None,
        heads: Sequence[tuple[int, int]] | None = None,
    ) -> HeadSet:
        pairs = list(pairs)
        out = Path(output_jsonl) if output_jsonl else None
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
        totals: dict[tuple[int, int], list[float]] = {}
        for index, pair in enumerate(tqdm(pairs, desc="Causal head discovery")):
            scores = self.score_pair(pair, heads=heads)
            for key, value in scores.items():
                totals.setdefault(key, []).append(value)
            if out:
                record = {
                    "sample_id": pair.sample_id or str(index),
                    "importance_scores": {
                        f"L{layer}_H{head}": value for (layer, head), value in scores.items()
                    },
                }
                with out.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
        averaged = [
            HeadScore(layer, head, sum(values) / len(values))
            for (layer, head), values in totals.items()
        ]
        return HeadSet(
            averaged,
            model_family=model_family,
            model_name=model_name,
            prototype_size=len(pairs),
            metadata={"method": "clean_to_conflict_last_token_prefill_patching"},
        )
