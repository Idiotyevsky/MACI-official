"""Generation-time causal validation and size-matched random controls."""

from __future__ import annotations

import random
from typing import Sequence

from .adapters import VLMAdapter


def random_head_control(
    num_layers: int,
    num_heads: int,
    k: int,
    *,
    seed: int,
    exclude: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    candidates = sorted(
        set((layer, head) for layer in range(num_layers) for head in range(num_heads)).difference(
            exclude
        )
    )
    if k > len(candidates):
        raise ValueError("k exceeds number of available heads")
    return random.Random(seed).sample(candidates, k)


def generate_with_ablation(
    adapter: VLMAdapter, image, question: str, heads, *, max_new_tokens: int = 64
) -> str:
    inputs = adapter.build_inputs(image, question)
    with adapter.suppress_heads(heads, scale=0.0):
        return adapter.generate(inputs, max_new_tokens=max_new_tokens)
