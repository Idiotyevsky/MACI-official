from types import SimpleNamespace

import torch

from maci.adapters import VLMAdapter


class ToyAdapter(VLMAdapter):
    layer_paths = ("layers",)


def make_adapter():
    attention = SimpleNamespace(o_proj=torch.nn.Linear(4, 4, bias=False))
    layer = SimpleNamespace(self_attn=attention)
    model = torch.nn.Module()
    model.layers = [layer]
    model.anchor = torch.nn.Parameter(torch.zeros(1))
    model.config = SimpleNamespace(
        text_config=SimpleNamespace(num_attention_heads=2, hidden_size=4)
    )
    return ToyAdapter(model, processor=None, family="llava")


def test_suppress_heads_scales_only_selected_slice():
    adapter = make_adapter()
    value = torch.ones(1, 2, 4)
    with adapter.suppress_heads([(0, 1)], scale=0.0):
        args = adapter.o_proj(0)._forward_pre_hooks
        hook = next(iter(args.values()))
        patched = hook(adapter.o_proj(0), (value,))[0]
    assert torch.equal(patched[..., :2], torch.ones(1, 2, 2))
    assert torch.equal(patched[..., 2:], torch.zeros(1, 2, 2))


def test_patch_head_changes_only_last_token():
    adapter = make_adapter()
    value = torch.zeros(1, 3, 4)
    replacement = torch.tensor([[7.0, 8.0]])
    with adapter.patch_head(0, 0, replacement):
        hook = next(iter(adapter.o_proj(0)._forward_pre_hooks.values()))
        patched = hook(adapter.o_proj(0), (value,))[0]
    assert torch.equal(patched[0, :2], torch.zeros(2, 4))
    assert torch.equal(patched[0, -1], torch.tensor([7.0, 8.0, 0.0, 0.0]))
