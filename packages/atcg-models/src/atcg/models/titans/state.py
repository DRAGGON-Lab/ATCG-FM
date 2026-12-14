"""ATCG-FM's versioned stream format for synbio-torch memory states."""

from collections.abc import Mapping
from typing import cast

from synbiotorch.models.titans import NeuralMemoryState
from torch import Tensor


def memory_state_dict(state: NeuralMemoryState) -> dict[str, object]:
    """Keep the context history distinct from the post-write read history on disk."""
    payload = state.state_dict()
    payload["kind"] = "titans_neural_memory"
    payload["format_version"] = 1
    payload["context_query_history"] = payload.pop("query_history")
    return payload


def restore_memory_state(payload: Mapping[str, object]) -> NeuralMemoryState:
    if payload.get("kind") != "titans_neural_memory" or payload.get("format_version") != 1:
        raise ValueError("unsupported TITANS neural-memory state")
    for key in ("fast_weights", "surprise"):
        values = payload.get(key)
        if not isinstance(values, Mapping) or not all(
            isinstance(name, str) and isinstance(value, Tensor)
            for name, value in cast(Mapping[object, object], values).items()
        ):
            raise TypeError("TITANS state mappings must contain string-to-tensor entries")
    if not isinstance(payload.get("output_query_history"), Tensor):
        raise TypeError("invalid TITANS output query history")
    return NeuralMemoryState.from_state_dict(
        {**payload, "query_history": payload.get("context_query_history")}
    )
