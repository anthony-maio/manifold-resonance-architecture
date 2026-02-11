import pytest
from unittest.mock import AsyncMock, MagicMock
from src.mra.graph import build_graph, should_continue


def test_should_continue_within_depth():
    state = {"cycle_count": 2}
    assert should_continue(state, max_cycles=5) == "continue"


def test_should_continue_at_limit():
    state = {"cycle_count": 5}
    assert should_continue(state, max_cycles=5) == "end"


def test_should_continue_over_limit():
    state = {"cycle_count": 7}
    assert should_continue(state, max_cycles=5) == "end"


def test_build_graph_returns_compiled():
    mock_nli = MagicMock()
    mock_embedder = MagicMock()
    mock_kg = MagicMock()
    mock_llm_factory = MagicMock()
    mock_inquiry_llm = AsyncMock()

    graph = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=mock_kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=3,
    )
    assert graph is not None
