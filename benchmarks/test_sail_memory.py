"""Standalone synthetic CPU checks. Run with pytest benchmarks/test_sail_memory.py."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from sail_memory import candidate
from torch.nn import functional as F

from atcg.models import GenomicLanguageModel, titans_mac_tiny


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    cfg = titans_mac_tiny(
        vocab_size=8,
        d_model=64,
        n_heads=4,
        n_layers=2,
        segment_length=32,
        memory_expansion_factor=4,
    )
    cfg = replace(cfg, blocks=tuple(replace(b, mlp_hidden_size=160) for b in cfg.blocks))
    return GenomicLanguageModel(cfg)


def scalar_chunk_reference(model, chunk):
    """Keep the original one-stream implementation. Freeze just the gradient anchor.

    Only for full segments and right-padded tails. Count from each segment start.
    """
    out = deepcopy(model)

    def anchored(mem):
        original = mem._write
        grad = mem._surprise_gradient
        anchor = None

        def write(weights, surprise, key, value, gates, position, create_graph):
            nonlocal anchor
            if position % chunk == 0:
                anchor = weights
            return original(weights, surprise, key, value, gates, position, create_graph)

        def gradient(weights, key, value, *, create_graph):
            # Take partial derivatives at the anchor, holding key and value fixed.
            # The identity views keep the outer graph and exclude pre-read gradients.
            view = {name: w.view_as(w) for name, w in anchor.items()}
            return grad(view, key, value, create_graph=create_graph)

        mem._write = write
        mem._surprise_gradient = gradient

    for block in out.blocks:
        anchored(block.mac.memory)
    return out


def exercise(model, tokens, valid):
    first = model.forward_segment(tokens[:, :32])
    memory = first.states[0].blocks[0]
    parameter = model.blocks[0].mac.memory.memory.in_projection.weight
    second = model.forward_segment(tokens[:, 32:64], first.states, valid_mask=valid)
    logits = second.logits[valid]
    loss = F.cross_entropy(logits, tokens[:, 33:65][valid])
    higher = torch.autograd.grad(
        memory.surprise["in_projection.weight"].square().mean(), parameter, retain_graph=True
    )[0]
    carry = torch.autograd.grad(
        loss, memory.fast_weights["in_projection.weight"], retain_graph=True
    )[0]
    assert higher.norm() > 0 and carry.norm() > 0
    loss.backward()
    tensors = {
        "first": first.logits.detach(),
        "second": second.logits.detach(),
        "loss": loss.detach(),
        "higher": higher,
        "carry": carry,
    }
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        tensors[name] = p.grad
    for row, state in enumerate(second.states):
        for layer, block in enumerate(state.blocks):
            for name, value in block.state_dict().items():
                for key, part in value.items() if isinstance(value, dict) else [("", value)]:
                    tensors[f"{row}/{layer}/{name}/{key}"] = part
    return tensors


@pytest.mark.parametrize("variant", ["direct", "batched", "partial1", "chunk16"])
def test_differentiable_writes(model, variant):
    tokens = torch.randint(4, (2, 65))
    valid = torch.ones(2, 32, dtype=torch.bool)
    valid[1, 19:] = False
    other = candidate(model, variant)
    baseline = (
        scalar_chunk_reference(model, 16 if variant == "chunk16" else 1)
        if variant in ("partial1", "chunk16")
        else model
    )
    expected = exercise(baseline, tokens, valid)
    actual = exercise(other, tokens, valid)
    if variant == "direct":
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-4)


@pytest.mark.parametrize("variant", ["direct", "batched", "partial1", "chunk16"])
def test_prefix_and_independent_streams(model, variant):
    other = candidate(model, variant).eval()
    tokens = torch.randint(4, (2, 32))
    changed = tokens.clone()
    changed[0, 11:] = (changed[0, 11:] + 1) % 4
    with torch.no_grad():
        a = other.forward_segment(tokens)
        b = other.forward_segment(changed)
    assert torch.equal(a.logits[0, :11], b.logits[0, :11])
    assert torch.equal(a.logits[1], b.logits[1])
    for x, y in zip(a.states[1].blocks, b.states[1].blocks, strict=True):
        torch.testing.assert_close(x.state_dict(), y.state_dict(), atol=0, rtol=0)
    assert not torch.equal(a.logits[0, 11:], b.logits[0, 11:])
    assert all(p.grad is None for p in model.parameters())


def test_padding_and_state_roundtrip(model):
    other = candidate(model, "batched").eval()
    tokens = torch.randint(4, (2, 32))
    with torch.no_grad():
        states = other.forward_segment(tokens).states
        frozen = other.forward_segment(
            tokens, states, valid_mask=torch.zeros_like(tokens, dtype=torch.bool)
        )
        for before, after in zip(states, frozen.states, strict=True):
            for x, y in zip(before.blocks, after.blocks, strict=True):
                for kind in ("fast_weights", "surprise"):
                    torch.testing.assert_close(getattr(x, kind), getattr(y, kind), atol=0, rtol=0)
        restored = tuple(other.state_from_dict(s.state_dict()) for s in states)
        torch.testing.assert_close(
            other.forward_segment(tokens, states).logits,
            other.forward_segment(tokens, restored).logits,
            atol=0,
            rtol=0,
        )
