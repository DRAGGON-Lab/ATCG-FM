"""Adapt synbio-torch's single-stream gated MAC to ATCG-FM block schedules."""

from __future__ import annotations

from typing import cast

import torch
from synbiotorch.models.titans import GatedMACBlock, MACOutput, NeuralMemoryState
from torch import Tensor, nn

from atcg.models.block import BlockOutput, SequenceBlock
from atcg.models.config import TitansMACBlockSpec
from atcg.models.state import SegmentExecution, StateBatch
from atcg.models.titans.diagnostics import observe_mac
from atcg.models.titans.dropout import forward_with_dropout


class TitansMACBlock(SequenceBlock):
    """Run one shared block with independent recurrent state for each batch row."""

    def __init__(self, *, spec: TitansMACBlockSpec, d_model: int, norm_eps: float) -> None:
        super().__init__()
        self.spec = spec
        self.mac = GatedMACBlock(
            d_model,
            num_heads=spec.n_heads,
            persistent_tokens=spec.persistent_tokens,
            segment_length=spec.segment_length,
            memory_expansion_factor=spec.memory_expansion_factor,
            projection_kernel_size=spec.projection_kernel_size,
            alpha_initial=spec.alpha_initial,
            eta_initial=spec.eta_initial,
            theta_initial=spec.theta_initial,
        )
        self.mac.attention.dropout = spec.dropout
        for norm in (self.mac.input_norm, self.mac.memory_norm, self.mac.mlp_norm):
            norm.eps = norm_eps
        if spec.mlp_hidden_size != self.mac.mlp_out.in_features:
            self.mac.mlp_in = nn.Linear(d_model, 2 * spec.mlp_hidden_size, bias=False)
            self.mac.mlp_out = nn.Linear(spec.mlp_hidden_size, d_model, bias=False)

    def initial_state(self) -> NeuralMemoryState:
        return self.mac.initial_state()

    def forward_segment(
        self,
        hidden_states: Tensor,
        states: StateBatch,
        *,
        execution: SegmentExecution,
    ) -> BlockOutput:
        batch_size, segment_length, _ = hidden_states.shape
        if segment_length != self.spec.segment_length:
            raise ValueError(
                "TITANS MAC requires segment length "
                f"{self.spec.segment_length}, got {segment_length}"
            )
        if len(states) != batch_size:
            raise ValueError("one MAC state is required per batch row")
        if execution.valid_mask.shape != hidden_states.shape[:2]:
            raise ValueError("valid_mask must match MAC batch and sequence dimensions")

        if not all(isinstance(state, NeuralMemoryState) for state in states):
            raise TypeError("TITANS MAC requires NeuralMemoryState per row")
        streams = cast(tuple[NeuralMemoryState, ...], states)
        with observe_mac(self.mac, execution) as diagnostics:
            if self.training and self.spec.dropout:
                output, next_states = forward_with_dropout(
                    self.mac, hidden_states, streams, execution
                )
            else:
                mode = "none" if execution.memory_mode == "disabled" else execution.memory_mode
                rows: list[MACOutput] = [
                    self.mac(
                        state,
                        hidden_states[row],
                        valid_mask=execution.valid_mask[row],
                        memory_mode=mode,
                        create_graph=self.training and torch.is_grad_enabled(),
                    )
                    for row, state in enumerate(streams)
                ]
                output = torch.stack([row.sequence for row in rows])
                next_states = tuple(row.state for row in rows)
        return BlockOutput(output, next_states, diagnostics)
