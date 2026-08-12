"""Conflict-probe feature extraction from resisting heads."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .adapters import VLMAdapter


def project_head(adapter: VLMAdapter, activation, layer: int, head: int):
    projection = adapter.o_proj(layer)
    start = head * adapter.head_dim
    weight = projection.weight[:, start : start + adapter.head_dim]
    return activation.to(weight.device, weight.dtype) @ weight.T


def extract_feature(
    adapter: VLMAdapter,
    image: Any,
    question: str,
    heads: Sequence[tuple[int, int]],
    *,
    aggregation: str = "mean",
) -> np.ndarray:
    """Capture last-token prefill heads, project through W_O, then aggregate."""
    captured = adapter.capture(adapter.build_inputs(image, question), heads)
    vectors = []
    for layer, head in heads:
        value = project_head(adapter, captured.values[(layer, head)], layer, head)
        vectors.append(value.detach().float().cpu().numpy().reshape(-1))
    if aggregation == "mean":
        return np.stack(vectors).mean(axis=0).astype(np.float32)
    if aggregation == "concat":
        return np.concatenate(vectors).astype(np.float32)
    raise ValueError("aggregation must be 'mean' or 'concat'")
