"""Unified Hugging Face adapters for the five model families used in MACI.

MACI intervenes at the input to the attention output projection (``o_proj``).
At that point the tensor is shaped ``[batch, sequence, n_heads * head_dim]``;
therefore a single query head occupies one contiguous ``head_dim`` slice.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

SUPPORTED_FAMILIES = ("qwen2_5_vl", "qwen3_vl", "llava", "llava_next", "internvl3")


def _first_attr(obj: Any, paths: Sequence[str]) -> Any:
    for path in paths:
        cur = obj
        try:
            for part in path.split("."):
                cur = getattr(cur, part)
            return cur
        except AttributeError:
            pass
    raise AttributeError(f"None of these module paths exists: {', '.join(paths)}")


def _move_to_device(inputs: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}


@dataclass
class CapturedActivations:
    """Last-token prefill activations before W_O, keyed by ``(layer, head)``."""

    values: dict[tuple[int, int], torch.Tensor]

    def numpy(self) -> dict[str, np.ndarray]:
        return {
            f"L{layer}_H{head}": value.detach().float().cpu().numpy()
            for (layer, head), value in self.values.items()
        }


class VLMAdapter:
    """Architecture-normalized access to attention heads and generation."""

    layer_paths: tuple[str, ...] = ()

    def __init__(self, model: torch.nn.Module, processor: Any, family: str):
        if family not in SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported family {family!r}; choose from {SUPPORTED_FAMILIES}")
        self.model = model
        self.processor = processor
        self.family = family
        self.layers = _first_attr(model, self.layer_paths)
        cfg = getattr(model.config, "text_config", model.config)
        self.num_heads = int(getattr(cfg, "num_attention_heads"))
        self.hidden_size = int(getattr(cfg, "hidden_size"))
        self.head_dim = self.hidden_size // self.num_heads

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def o_proj(self, layer: int) -> torch.nn.Module:
        return _first_attr(self.layers[layer], ("self_attn.o_proj", "attention.wo"))

    def build_inputs(self, image: Any, question: str, answer_prefix: str = "") -> dict[str, Any]:
        if self.family.startswith("qwen") or self.family == "internvl3":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question},
                    ],
                }
            ]
            text = (
                self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                + answer_prefix
            )
        elif self.family == "llava":
            text = f"USER: <image>\n{question}\nASSISTANT:{answer_prefix}"
        else:
            text = f"[INST] <image>\n{question} [/INST]{answer_prefix}"
        inputs = self.processor(text=[text], images=[image], return_tensors="pt")
        return _move_to_device(inputs, self.device)

    def forward(self, inputs: Mapping[str, Any]):
        return self.model(**inputs, use_cache=False, return_dict=True)

    def next_token_logprob(self, inputs: Mapping[str, Any], token_id: int) -> float:
        with torch.inference_mode():
            logits = self.forward(inputs).logits[:, -1, :].float()
            return float(torch.log_softmax(logits, dim=-1)[0, token_id].item())

    def hallucination_advantage(
        self, inputs: Mapping[str, Any], hallucinated_token_id: int, factual_token_id: int
    ) -> float:
        with torch.inference_mode():
            logits = self.forward(inputs).logits[:, -1, :].float()
            logp = torch.log_softmax(logits, dim=-1)
            return float((logp[0, hallucinated_token_id] - logp[0, factual_token_id]).item())

    def capture(
        self, inputs: Mapping[str, Any], heads: Sequence[tuple[int, int]]
    ) -> CapturedActivations:
        wanted = set(heads)
        by_layer: dict[int, set[int]] = {}
        for layer, head in wanted:
            by_layer.setdefault(layer, set()).add(head)
        captured: dict[tuple[int, int], torch.Tensor] = {}
        handles = []

        def make_hook(layer_idx: int):
            def hook(_module, args):
                x = args[0]
                shaped = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim)
                for head_idx in by_layer[layer_idx]:
                    captured[(layer_idx, head_idx)] = shaped[:, -1, head_idx, :].detach().clone()

            return hook

        for layer in by_layer:
            handles.append(self.o_proj(layer).register_forward_pre_hook(make_hook(layer)))
        try:
            with torch.inference_mode():
                self.forward(inputs)
        finally:
            for handle in handles:
                handle.remove()
        missing = wanted.difference(captured)
        if missing:
            raise RuntimeError(f"Failed to capture heads: {sorted(missing)}")
        return CapturedActivations(captured)

    @contextmanager
    def patch_head(
        self, layer: int, head: int, replacement: torch.Tensor, *, last_token_only: bool = True
    ) -> Iterator[None]:
        """Temporarily replace one pre-W_O head activation."""
        replacement = replacement.detach()

        def hook(_module, args):
            x = args[0]
            shaped = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).clone()
            token_slice = slice(-1, None) if last_token_only else slice(None)
            value = replacement.to(device=x.device, dtype=x.dtype).reshape(1, 1, self.head_dim)
            shaped[:, token_slice, head, :] = value
            return (shaped.reshape_as(x), *args[1:])

        handle = self.o_proj(layer).register_forward_pre_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @contextmanager
    def suppress_heads(
        self, heads: Sequence[tuple[int, int]], scale: float = 0.0
    ) -> Iterator[None]:
        """Scale selected head outputs during both prefill and autoregressive decoding."""
        by_layer: dict[int, list[int]] = {}
        for layer, head in heads:
            by_layer.setdefault(layer, []).append(head)
        handles = []

        def make_hook(head_indices: list[int]):
            def hook(_module, args):
                x = args[0]
                shaped = x.reshape(x.shape[0], x.shape[1], self.num_heads, self.head_dim).clone()
                shaped[:, :, head_indices, :] *= scale
                return (shaped.reshape_as(x), *args[1:])

            return hook

        for layer, head_indices in by_layer.items():
            handles.append(self.o_proj(layer).register_forward_pre_hook(make_hook(head_indices)))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def generate(
        self, inputs: Mapping[str, Any], *, max_new_tokens: int = 64, **generation_kwargs: Any
    ) -> str:
        kwargs = {"do_sample": False, "max_new_tokens": max_new_tokens, **generation_kwargs}
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        prompt_length = int(inputs["input_ids"].shape[1])
        return self.processor.batch_decode(
            output[:, prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()


class QwenAdapter(VLMAdapter):
    layer_paths = (
        "model.language_model.layers",
        "model.layers",
    )


class LlavaAdapter(VLMAdapter):
    layer_paths = (
        "language_model.model.layers",
        "model.language_model.layers",
        "model.layers",
    )


class InternVLAdapter(VLMAdapter):
    layer_paths = (
        "language_model.model.layers",
        "model.language_model.layers",
        "model.layers",
    )


def load_adapter(
    family: str,
    name_or_path: str,
    *,
    dtype: str = "bfloat16",
    device_map: str = "auto",
    trust_remote_code: bool | None = None,
) -> VLMAdapter:
    """Load a supported VLM using public Transformers APIs."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported family {family!r}; choose from {SUPPORTED_FAMILIES}")
    torch_dtype = getattr(torch, dtype)
    if trust_remote_code is None:
        trust_remote_code = family == "internvl3"
    processor = AutoProcessor.from_pretrained(name_or_path, trust_remote_code=trust_remote_code)
    model = AutoModelForImageTextToText.from_pretrained(
        name_or_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    ).eval()
    cls = (
        QwenAdapter
        if family.startswith("qwen")
        else (InternVLAdapter if family == "internvl3" else LlavaAdapter)
    )
    return cls(model, processor, family)
