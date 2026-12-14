"""TITANS neural memory as a controlled standard-shell mixer substitution."""

from __future__ import annotations

from dataclasses import replace

import torch
from synbiotorch.models.titans import NeuralMemory, NeuralMemoryState
from torch import Tensor

from atcg.models.config import TitansMemorySpec
from atcg.models.mixers.base import MixerOutput, SequenceMixer, fresh_state_batch
from atcg.models.state import RecurrentState, SegmentExecution, StateBatch
from atcg.models.titans.diagnostics import observe_frozen_gates, observe_gates


class TitansMemoryMixer(SequenceMixer):
    """Neural long-term memory isolated inside the standard ATCG block shell."""

    def __init__(self, *, d_model: int, spec: TitansMemorySpec) -> None:
        super().__init__()
        self.memory = NeuralMemory(
            d_model,
            expansion_factor=spec.expansion_factor,
            projection_kernel_size=spec.projection_kernel_size,
            alpha_initial=spec.alpha_initial,
            eta_initial=spec.eta_initial,
            theta_initial=spec.theta_initial,
            silu_projection=True,
        )

    def initial_state(self) -> RecurrentState:
        state = self.memory.initial_state()
        return replace(state, output_query_history=torch.zeros_like(state.query_history))

    def forward(self, hidden_states: Tensor) -> Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape (batch, sequence, channels)")
        execution = SegmentExecution(
            valid_mask=torch.ones(
                hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device
            )
        )
        return self.mix_segment(
            hidden_states,
            fresh_state_batch(self, hidden_states.shape[0]),
            execution=execution,
        ).hidden_states

    def mix_segment(
        self,
        hidden_states: Tensor,
        states: StateBatch,
        *,
        execution: SegmentExecution,
    ) -> MixerOutput:
        if len(states) != hidden_states.shape[0]:
            raise ValueError("one mixer state is required per batch row")
        if execution.valid_mask.shape != hidden_states.shape[:2]:
            raise ValueError("valid_mask must match mixer batch and sequence dimensions")
        if execution.memory_mode == "disabled":
            return MixerOutput(torch.zeros_like(hidden_states), states)

        rows: list[Tensor] = []
        next_states: list[NeuralMemoryState] = []
        inputs = hidden_states * execution.valid_mask.unsqueeze(-1)
        adaptive = execution.memory_mode == "adaptive"
        with observe_gates(self.memory) as diagnostics:
            if not adaptive:
                observe_frozen_gates(self.memory, inputs)
            for row, state in enumerate(states):
                if not isinstance(state, NeuralMemoryState):
                    raise TypeError("TITANS memory mixer requires NeuralMemoryState per row")
                next_state, retrieval = self.memory.update_and_read(
                    state,
                    inputs[row],
                    valid_mask=execution.valid_mask[row],
                    query_history=state.query_history,
                    update_memory=adaptive,
                    create_graph=self.training and torch.is_grad_enabled(),
                )
                rows.append(retrieval)
                next_states.append(next_state)
        return MixerOutput(
            hidden_states=torch.stack(rows).to(hidden_states),
            states=tuple(next_states),
            diagnostics=diagnostics,
        )
