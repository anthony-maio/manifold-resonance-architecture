import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from src.mra.nodes.prioritizer import (
    update_manifold,
    generate_inquiry,
    prioritizer_node,
)


@pytest.fixture
def kg():
    return KnowledgeGraph()


@pytest.fixture
def mock_inquiry_llm():
    mock = AsyncMock()
    mock.ainvoke.return_value = MagicMock(
        content="What specific evidence distinguishes transformer attention from biological selective attention mechanisms?"
    )
    return mock


def test_update_manifold(kg, sample_perspectives, sample_dissonance_pairs):
    update_manifold(kg, "transformers", sample_perspectives, sample_dissonance_pairs, 0.75)
    assert "transformers" in kg.graph
    assert kg.graph.nodes["transformers"]["stress_score"] == 0.75


def test_update_manifold_adds_edges(kg, sample_perspectives, sample_dissonance_pairs):
    update_manifold(kg, "transformers", sample_perspectives, sample_dissonance_pairs, 0.75)
    assert kg.graph.number_of_edges() > 0


@pytest.mark.asyncio
async def test_generate_inquiry(mock_inquiry_llm, sample_dissonance_pairs):
    inquiry = await generate_inquiry(
        "transformers", sample_dissonance_pairs, mock_inquiry_llm
    )
    assert isinstance(inquiry, str)
    assert len(inquiry) > 10


@pytest.mark.asyncio
async def test_prioritizer_node(
    kg, mock_inquiry_llm, sample_perspectives, sample_dissonance_pairs
):
    state = {
        "current_concept": "transformers",
        "perspectives": sample_perspectives,
        "dissonance_pairs": sample_dissonance_pairs,
        "stress_score": 0.75,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }
    result = await prioritizer_node(
        state, kg=kg, llm=mock_inquiry_llm
    )
    assert result["manifold_updated"] is True
    assert result["cycle_count"] == 1
    assert isinstance(result["inquiry"], str)
    assert len(result["history"]) == 1
