"""Isolated 4SAIL microbenchmark operators. No changes to model presets or dispatch."""

from copy import deepcopy
from types import MethodType

import torch
from synbiotorch.models.titans import NeuralMemoryState
from torch.nn import functional as F

from atcg.models.block import BlockOutput
from atcg.models.titans.mac import TitansMACBlock


def _direct(memory, weights, inputs):
    """Same affine maps, GELU and residual LayerNorm without per-call module rebinding."""
    hidden = F.linear(inputs, weights["in_projection.weight"], weights["in_projection.bias"])
    result = F.linear(
        F.gelu(hidden), weights["out_projection.weight"], weights["out_projection.bias"]
    )
    norm = memory.memory.normalization
    return inputs + F.layer_norm(
        result,
        norm.normalized_shape,
        weights["normalization.weight"],
        weights["normalization.bias"],
        norm.eps,
    )


def _batched_read(weights, x, eps):
    """x is [stream, position, feature]. Each stream owns a different pair of matrices."""

    def affine(z, name):
        return (
            torch.bmm(z, weights[name + ".weight"].transpose(1, 2))
            + weights[name + ".bias"][:, None]
        )

    y = affine(F.gelu(affine(x, "in_projection")), "out_projection")
    normalized = F.layer_norm(y, (y.shape[-1],), eps=eps)
    return x + (
        normalized * weights["normalization.weight"][:, None]
        + weights["normalization.bias"][:, None]
    )


def _gradients(weights, keys, values, eps, training):
    """Independent gradient per key at the incoming weights, including within a chunk."""
    with torch.enable_grad():
        if keys.size(1) == 1:
            prediction = _batched_read(weights, keys, eps)
            variables = weights
        else:
            # Differentiate wrt the expanded views, not their shared source. The outer
            # backward still propagates through expand to the chunk-entry weights.
            variables = {
                k: w[:, None].expand(-1, keys.size(1), *w.shape[1:]).flatten(0, 1)
                for k, w in weights.items()
            }
            prediction = _batched_read(variables, keys.reshape(-1, 1, keys.size(2)), eps)
        loss = (prediction.reshape_as(values) - values).square().sum() * 0.5
        gradients = torch.autograd.grad(loss, tuple(variables.values()), create_graph=training)
    return {
        k: g.reshape(*keys.shape[:2], *weights[k].shape[1:])
        for k, g in zip(variables, gradients, strict=True)
    }


def _stack(states, field):
    mappings = [getattr(s, field) for s in states]
    return {k: torch.stack([m[k] for m in mappings]) for k in mappings[0]}


def _scan(weights, surprise, keys, values, queries, gates, valid, eps, chunk, training):
    """Chunk 1 preserves sequential writes. Larger chunks change the gradient anchor."""
    # Unbind once. Indexing a large tensor separately at every position otherwise
    # sends a full, mostly-zero slice gradient through autograd for each index.
    gates_by_name = {
        name: (
            (1 - gates.alpha[name]).unbind(1),
            gates.eta[name].unbind(1),
            gates.theta[name].unbind(1),
        )
        for name in weights
    }
    # One CPU check per segment avoids two selects per parameter at every full step.
    padded = not bool(valid.all())
    masks = {
        ndim: valid.reshape(*valid.shape, *([1] * (ndim - 1))).unbind(1)
        for ndim in {w.ndim for w in weights.values()}
    }
    reads = []
    positions = queries.unbind(1)
    for start in range(0, keys.size(1), chunk):
        end = min(start + chunk, keys.size(1))
        gradients = _gradients(weights, keys[:, start:end], values[:, start:end], eps, training)
        by_time = {name: g.unbind(1) for name, g in gradients.items()}
        for t in range(start, end):
            for name, w in weights.items():
                decay, momentum, rate = gates_by_name[name]
                delta = momentum[t] * surprise[name] - rate[t] * by_time[name][t - start]
                updated = decay[t] * w + delta
                if padded:
                    mask = masks[w.ndim][t]
                    delta = torch.where(mask, delta, surprise[name])
                    updated = torch.where(mask, updated, w)
                surprise[name] = delta
                weights[name] = updated
            if not training:
                weights = {k: v.detach().requires_grad_() for k, v in weights.items()}
                surprise = {k: v.detach() for k, v in surprise.items()}
            reads.append(_batched_read(weights, positions[t][:, None], eps))
    return weights, surprise, torch.cat(reads, dim=1) * valid.unsqueeze(-1)


def _attention(mac, retrieval, context, valid):
    """Use all keys and values but only current queries. Preserve the two causal streams."""
    batch, length, width = context.shape
    persistent = mac.persistent_tokens.expand(batch, -1, -1)
    layout = torch.cat((persistent, retrieval, context), dim=1)
    module = mac.attention
    q, k, v = F.linear(layout, module.in_proj_weight, module.in_proj_bias).chunk(3, dim=-1)

    def heads(x):
        return x.reshape(batch, x.size(1), module.num_heads, -1).transpose(1, 2)

    q, k, v = heads(q[:, -length:]), heads(k), heads(v)
    positions = torch.arange(length, device=context.device)
    allowed = (positions[:, None] >= positions[None, :]) & valid[:, None, :]
    allowed = F.pad(allowed.repeat(1, 1, 2), (persistent.size(1), 0), value=True)
    scores = (q @ k.transpose(-1, -2)) / (q.size(-1) ** 0.5)
    probs = scores.masked_fill(~allowed[:, None], -torch.inf).softmax(-1)
    return module.out_proj((probs @ v).transpose(1, 2).reshape(batch, length, width))


class _BatchedBlock(TitansMACBlock):
    def __init__(self, original, variant):
        # The benchmark owns a private model copy. Keep its registered parameter names.
        torch.nn.Module.__init__(self)
        self.mac = original.mac
        self.spec = original.spec
        self.chunk = 16 if variant == "chunk16" else 1
        self.partial = variant == "partial1"

    def forward_segment(self, hidden_states, states, *, execution):
        if execution.memory_mode != "adaptive" or self.spec.dropout:
            raise ValueError("benchmark requires adaptive memory and zero dropout")
        mac = self.mac
        memory = mac.memory
        valid = execution.valid_mask
        if len(states) != len(hidden_states) or hidden_states.size(1) != mac.segment_length:
            raise ValueError("invalid benchmark shape")
        weights = _stack(states, "fast_weights")
        if not torch.is_grad_enabled():
            weights = {k: w.requires_grad_() for k, w in weights.items()}
        surprise = _stack(states, "surprise")
        eps = memory.memory.normalization.eps

        def project(name, rows, field):
            history = torch.stack([getattr(state, field) for state in states])
            combined = torch.cat((history, rows), dim=1)
            linear = getattr(memory, name + "_projection")
            conv = getattr(memory, name + "_convolution")
            projected = memory.projection_activation(linear(combined))
            result = conv(projected.transpose(1, 2)).transpose(1, 2)
            return result, combined[:, -history.size(1) :]

        context = (mac.input_norm(hidden_states) + mac.position_embeddings) * valid.unsqueeze(-1)
        pre, query_history = project("query", context, "query_history")
        retrieval = _batched_read(weights, memory._unit(pre), eps)
        sequence = hidden_states + _attention(mac, retrieval, context, valid)
        inputs = mac.memory_norm(sequence) * valid.unsqueeze(-1)
        keys, write_history = project("key", inputs, "write_history")
        values, _ = project("value", inputs, "write_history")
        queries, output_history = project("query", inputs, "output_query_history")
        # The reference first write can differentiate through the segment pre-read.
        # Match the chunked gradient convention in a separate single-position control.
        if self.partial:
            with torch.enable_grad():
                weights = {k: w.view_as(w) for k, w in weights.items()}
        weights, surprise, post = _scan(
            weights,
            surprise,
            memory._unit(keys),
            values,
            memory._unit(queries),
            memory.gates(inputs),
            valid,
            eps,
            self.chunk,
            self.training and torch.is_grad_enabled(),
        )
        next_states = tuple(
            NeuralMemoryState(
                {k: v[i] for k, v in weights.items()},
                {k: v[i] for k, v in surprise.items()},
                query_history[i],
                write_history[i],
                output_history[i],
            )
            for i in range(len(states))
        )
        sequence = sequence + mac.output_gate(torch.cat((sequence, post), dim=-1)).sigmoid() * post
        gate, values = mac.mlp_in(mac.mlp_norm(sequence)).chunk(2, dim=-1)
        return BlockOutput(sequence + mac.mlp_out(F.silu(gate) * values), next_states)


def candidate(reference, variant):
    """Return an independent model for the fixed, two-block CPU smoke fixture only."""
    if variant not in ("direct", "batched", "partial1", "chunk16"):
        raise ValueError("unknown benchmark variant")
    param = next(reference.parameters())
    if param.device.type != "cpu" or param.dtype != torch.float32:
        raise ValueError("benchmark requires CPU FP32")
    model = deepcopy(reference)
    if model.config.vocab_size != 8 or model.config.d_model != 64 or len(model.blocks) != 2:
        raise ValueError("expected the micro 4SAIL fixture")
    for index, block in enumerate(model.blocks):
        if (
            not isinstance(block, TitansMACBlock)
            or block.spec.segment_length != 32
            or block.spec.memory_expansion_factor != 4
            or block.spec.dropout
        ):
            raise ValueError("expected 32-symbol MAC segments")
        if variant == "direct":
            mem = block.mac.memory
            mem._functional_memory = MethodType(_direct, mem)
        else:
            model.blocks[index] = _BatchedBlock(block, variant)
    return model.train(reference.training)


def timed_pass(model, tokens, capture=False):
    """A single CPU FP32 forward and outer backward on a closed ABCD fixture.

    Do not step the optimizer. All repetitions see the same parameters and inputs.
    """
    from time import perf_counter

    if tokens.device.type != "cpu" or tokens.ndim != 2 or tokens.shape[1] != 257:
        raise ValueError("expected 256 CPU targets per document")
    if not torch.all((tokens[:, 1:] >= 0) & (tokens[:, 1:] < 4)):
        raise ValueError("expected only 4SAIL symbols as targets")
    if not torch.all(tokens[:, 0] == 5) or not model.training:
        raise ValueError("expected BOS inputs and training mode")
    model.zero_grad(set_to_none=True)
    outputs = []
    states = None
    length = model.config.segment_length
    started = perf_counter()
    for offset in range(0, 256, length):
        result = model.forward_segment(tokens[:, offset : offset + length], states)
        states = result.states
        outputs.append(result.logits)
    logits = torch.cat(outputs, dim=1)
    loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
    forward = perf_counter()
    loss.backward()
    backward = perf_counter()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite loss")
    record = {
        "forward_ms": (forward - started) * 1000,
        "backward_ms": (backward - forward) * 1000,
        "total_ms": (backward - started) * 1000,
    }
    if not capture:
        return record, None

    state_parts = []
    for state in states:
        for block in state.blocks:
            if block is None:
                continue
            state_parts.extend(
                [
                    *block.fast_weights.values(),
                    *block.surprise.values(),
                    block.query_history,
                    block.write_history,
                    block.output_query_history,
                ]
            )
    tensors = {
        "logits": logits.detach(),
        "loss": loss.detach(),
        "gradients": torch.cat([p.grad.flatten() for p in model.parameters()]),
    }
    if state_parts:
        tensors["state"] = torch.cat([part.detach().flatten() for part in state_parts])
    if not all(torch.isfinite(tensor).all() for tensor in tensors.values()):
        raise FloatingPointError("nonfinite benchmark tensors")
    return record, tensors
