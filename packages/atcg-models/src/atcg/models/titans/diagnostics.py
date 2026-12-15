"""Collect ATCG-FM diagnostics without retaining the shared memory's autograd graph."""

from collections.abc import Generator
from contextlib import contextmanager

import torch
from synbiotorch.models.titans import GatedMACBlock, NeuralMemory
from synbiotorch.models.titans.memory import ParameterGates
from torch import Tensor, nn

from atcg.models.state import SegmentExecution


@contextmanager
def observe_gates(memory: NeuralMemory) -> Generator[dict[str, Tensor]]:
    """Reduce the gate values already computed by the shared module for each row."""
    rows: list[Tensor] = []

    def collect(_module: nn.Module, _inputs: tuple[Tensor, ...], gates: ParameterGates) -> None:
        rows.append(
            torch.stack(
                [
                    torch.stack([v.detach().float().mean() for v in values.values()]).mean()
                    for values in (gates.alpha, gates.eta, gates.theta)
                ]
            )
        )

    diagnostics: dict[str, Tensor] = {}
    with memory.gates.register_forward_hook(collect):
        yield diagnostics
    if rows:
        means = torch.stack(rows).mean(dim=0)
        diagnostics.update(memory_alpha=means[0], memory_eta=means[1], memory_theta=means[2])


@torch.no_grad()
def observe_frozen_gates(memory: NeuralMemory, inputs: Tensor) -> None:
    """Frozen reads skip the update heads. Evaluate them only for diagnostics."""
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        for row in inputs.to(dtype=next(memory.parameters()).dtype):
            memory.gates(row)


@contextmanager
def observe_mac(mac: GatedMACBlock, execution: SegmentExecution) -> Generator[dict[str, Tensor]]:
    """Observe shared gate activations only during this segment."""
    if execution.memory_mode == "disabled":
        yield {}
        return

    output_gates: list[Tensor] = []
    frozen_inputs: list[Tensor] = []

    def observe_output(_module: nn.Module, _inputs: tuple[Tensor, ...], logits: Tensor) -> None:
        output_gates.append(logits.detach().sigmoid().float().mean())

    def observe_norm(_module: nn.Module, _inputs: tuple[Tensor, ...], normalized: Tensor) -> None:
        if execution.memory_mode == "frozen":
            frozen_inputs.append(normalized.detach())

    with (
        observe_gates(mac.memory) as diagnostics,
        mac.output_gate.register_forward_hook(observe_output),
        mac.memory_norm.register_forward_hook(observe_norm),
    ):
        yield diagnostics
        if frozen_inputs:
            masked = torch.stack(frozen_inputs) * execution.valid_mask.unsqueeze(-1)
            observe_frozen_gates(mac.memory, masked)
        diagnostics["memory_output_gate"] = torch.stack(output_gates).mean()
