"""Training-only dropout placement for ATCG-FM gated MAC experiments."""

import torch
from synbiotorch.models.titans import GatedMACBlock, NeuralMemoryState, mac_attention_mask
from torch import Tensor
from torch.nn import functional as F

from atcg.models.state import SegmentExecution


def forward_with_dropout(
    mac: GatedMACBlock,
    hidden_states: Tensor,
    states: tuple[NeuralMemoryState, ...],
    execution: SegmentExecution,
) -> tuple[Tensor, tuple[NeuralMemoryState, ...]]:
    """Use the shared parameters and memory scan with ATCG's batched dropout masks."""
    p = mac.attention.dropout
    valid = execution.valid_mask
    context = mac.input_norm(hidden_states) + mac.position_embeddings.to(hidden_states)
    context = context * valid.unsqueeze(-1)
    enabled = execution.memory_mode != "disabled"
    reads = (
        [mac.memory.read_with_history(state, context[row]) for row, state in enumerate(states)]
        if enabled
        else []
    )
    retrieval = (
        torch.stack([value for value, _ in reads]).to(context)
        if enabled
        else torch.zeros_like(context)
    )

    persistent = mac.persistent_tokens.to(context).expand(len(states), -1, -1)
    layout = torch.cat((persistent, retrieval, context), dim=1)
    blocked = mac_attention_mask(
        mac.persistent_token_count, mac.segment_length, device=layout.device
    )
    padding = F.pad(~valid.repeat(1, 2), (mac.persistent_token_count, 0))
    # need_weights selects explicit attention math for second-order memory gradients.
    attended, _ = mac.attention(
        layout, layout, layout, attn_mask=blocked, key_padding_mask=padding, need_weights=True
    )
    # Keep the batch-major dropout mask order used by ATCG checkpoints.
    attended_segment = attended[:, -mac.segment_length :].contiguous()
    sequence = hidden_states + F.dropout(attended_segment, p=p)

    if enabled:
        outputs = [
            mac.memory.update_and_read(
                state,
                mac.memory_norm(sequence[row]) * valid[row].unsqueeze(-1),
                valid_mask=valid[row],
                query_history=reads[row][1],
                update_memory=execution.memory_mode == "adaptive",
                create_graph=torch.is_grad_enabled(),
            )
            for row, state in enumerate(states)
        ]
        states = tuple(state for state, _ in outputs)
        post = torch.stack([value for _, value in outputs]).to(sequence)
        output_gate = mac.output_gate(torch.cat((sequence, post), dim=-1)).sigmoid()
        sequence = sequence + F.dropout(output_gate * post, p=p)

    gate, values = mac.mlp_in(mac.mlp_norm(sequence)).chunk(2, dim=-1)
    mlp = mac.mlp_out(F.dropout(F.silu(gate) * values, p=p))
    return sequence + F.dropout(mlp, p=p), states
