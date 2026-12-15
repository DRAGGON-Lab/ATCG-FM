"""ATCG-FM's batching, initialization, and state contract around shared TITANS."""

import pytest
import torch
from synbiotorch.models.titans import GatedMACBlock, MACOutput, NeuralMemory, NeuralMemoryState

from atcg.models import (
    AttentionSpec,
    GenomicLanguageModel,
    MemoryMode,
    ModelConfig,
    SegmentExecution,
    StandardBlockSpec,
    TitansMACBlockSpec,
    TitansMemorySpec,
)
from atcg.models.mixers.titans_memory import TitansMemoryMixer
from atcg.models.titans.mac import TitansMACBlock


@pytest.mark.parametrize("mode", ["adaptive", "frozen", "disabled"])
def test_mac_batch_matches_independent_shared_blocks(mode: MemoryMode) -> None:
    torch.manual_seed(47)
    spec = TitansMACBlockSpec(n_heads=2, mlp_hidden_size=24, segment_length=4)
    block = TitansMACBlock(spec=spec, d_model=8, norm_eps=1e-5).eval()
    assert isinstance(block.mac, GatedMACBlock)
    hidden = torch.randn(2, 4, 8)
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    states = (block.initial_state(), block.initial_state())

    batch = block.forward_segment(
        hidden, states, execution=SegmentExecution(valid_mask=mask, memory_mode=mode)
    )
    for row, state in enumerate(states):
        expected: MACOutput = block.mac(
            state,
            hidden[row],
            valid_mask=mask[row],
            memory_mode="none" if mode == "disabled" else mode,
            create_graph=False,
        )
        actual = batch.states[row]
        assert isinstance(actual, NeuralMemoryState)
        torch.testing.assert_close(batch.hidden_states[row], expected.sequence)
        torch.testing.assert_close(actual.state_dict(), expected.state.state_dict())
        if mode == "disabled":
            assert actual is state
    if mode == "disabled":
        assert not batch.diagnostics
    else:
        assert "memory_output_gate" in batch.diagnostics
        assert all(not scalar.requires_grad for scalar in batch.diagnostics.values())


def test_mixed_schedule_preserves_gate_priors_and_padded_stream_state() -> None:
    torch.manual_seed(53)
    config = ModelConfig(
        vocab_size=16,
        d_model=8,
        norm_eps=1e-4,
        max_seq_len=4,
        blocks=(
            StandardBlockSpec(AttentionSpec(n_heads=2), mlp_hidden_size=24),
            TitansMACBlockSpec(n_heads=2, segment_length=4, mlp_hidden_size=18, alpha_initial=0.02),
            StandardBlockSpec(TitansMemorySpec(eta_initial=0.7), mlp_hidden_size=24),
        ),
    )
    model = GenomicLanguageModel(config)
    mac = model.blocks[1]
    assert isinstance(mac, TitansMACBlock)
    assert mac.mac.mlp_out.in_features == 18
    assert mac.mac.memory_norm.eps == config.norm_eps
    mixer = model.get_submodule("blocks.2.mixer")
    assert isinstance(mixer, TitansMemoryMixer)
    assert isinstance(mixer.memory, NeuralMemory)
    assert isinstance(mixer.memory.projection_activation, torch.nn.SiLU)

    ids = torch.randint(0, 16, (2, 4))
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    output = model.forward_segment(ids, valid_mask=mask)
    assert output.diagnostics["block.1.memory_alpha"].item() == pytest.approx(0.02)
    assert output.diagnostics["block.2.memory_eta"].item() == pytest.approx(0.7)
    assert output.states[0].blocks[0] is None
    saved = tuple(model.state_from_dict(state.state_dict()) for state in output.states)
    second = model.forward_segment(ids, output.states)
    second.logits.square().mean().backward()
    for memory in (mac.mac.memory, mixer.memory):
        grad = memory.key_projection.weight.grad
        assert grad is not None and torch.isfinite(grad).all()

    model.eval()
    resumed = model.forward_segment(ids, saved)
    torch.testing.assert_close(resumed.logits, second.logits.detach())
    changed = ids.masked_fill(~mask, 0)
    changed_output = model.forward_segment(changed, valid_mask=mask)
    continued = model.forward_segment(ids, changed_output.states)
    torch.testing.assert_close(continued.logits, resumed.logits)


def test_projection_kernel_requires_causal_history() -> None:
    with pytest.raises(ValueError, match="projection_kernel_size"):
        TitansMACBlockSpec(n_heads=2, mlp_hidden_size=24, projection_kernel_size=1)
    with pytest.raises(ValueError, match="projection_kernel_size"):
        TitansMemorySpec(projection_kernel_size=1)


@pytest.mark.parametrize("mode", ["adaptive", "frozen", "disabled"])
def test_custom_dropout_is_training_only_and_reproducible(mode: MemoryMode) -> None:
    spec = TitansMACBlockSpec(n_heads=2, mlp_hidden_size=18, segment_length=4, dropout=0.2)
    block = TitansMACBlock(spec=spec, d_model=8, norm_eps=1e-5)
    hidden = torch.randn(2, 4, 8, requires_grad=True)
    valid = torch.tensor([[True, True, True, True], [True, True, False, False]])
    execution = SegmentExecution(valid_mask=valid, memory_mode=mode)
    states = (block.initial_state(), block.initial_state())

    torch.manual_seed(67)
    first = block.forward_segment(hidden, states, execution=execution)
    torch.manual_seed(67)
    replay = block.forward_segment(hidden, states, execution=execution)
    torch.testing.assert_close(first.hidden_states, replay.hidden_states)
    fresh = block.forward_segment(hidden, states, execution=execution)
    assert not torch.equal(first.hidden_states, fresh.hidden_states)
    first.hidden_states[valid].square().mean().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    if mode == "adaptive":
        grad = block.mac.memory.key_projection.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
    elif mode == "disabled":
        assert first.states[0] is states[0]
        assert not first.diagnostics

    block.eval()
    evaluated = block.forward_segment(hidden, states, execution=execution)
    shared: MACOutput = block.mac(
        states[0],
        hidden[0],
        valid_mask=valid[0],
        memory_mode="none" if mode == "disabled" else mode,
        create_graph=False,
    )
    torch.testing.assert_close(evaluated.hidden_states[0], shared.sequence)
