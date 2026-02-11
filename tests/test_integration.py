import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from src.mra.graph import build_graph
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from src.mra.nodes.interrogator import LENSES


def _mock_perspective(lens_name):
    return json.dumps({
        "claim": f"Claim from {lens_name}",
        "reasoning": f"Reasoning from {lens_name} perspective on this topic.",
        "confidence": 0.7,
    })


@pytest.fixture
def mock_nli():
    nli = MagicMock()
    nli.predict.return_value = {
        "entailment": 0.1,
        "neutral": 0.2,
        "contradiction": 0.7,
    }
    return nli


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.cosine_similarity.return_value = 0.65
    return embedder


@pytest.fixture
def mock_llm_factory():
    call_idx = 0
    def factory(temperature: float):
        nonlocal call_idx
        mock = AsyncMock()
        lens_name = LENSES[call_idx % len(LENSES)]["name"]
        mock.ainvoke.return_value = MagicMock(
            content=_mock_perspective(lens_name)
        )
        call_idx += 1
        return mock
    return factory


@pytest.fixture
def mock_inquiry_llm():
    mock = AsyncMock()
    mock.ainvoke.return_value = MagicMock(
        content="What evidence resolves this tension?"
    )
    return mock


@pytest.mark.asyncio
async def test_full_pipeline_single_cycle(
    mock_nli, mock_embedder, mock_llm_factory, mock_inquiry_llm
):
    kg = KnowledgeGraph()

    compiled = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=1,
    )

    initial_state = {
        "current_concept": "transformer architecture",
        "perspectives": [],
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }

    result = await compiled.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": "test"}},
    )

    # Verify pipeline completed
    assert result["cycle_count"] == 1
    assert result["manifold_updated"] is True
    assert len(result["perspectives"]) == 5
    assert len(result["dissonance_pairs"]) == 10
    assert result["stress_score"] > 0
    assert isinstance(result["inquiry"], str)
    assert len(result["history"]) == 1

    # Verify manifold was updated
    assert "transformer architecture" in kg.graph
    assert kg.graph.number_of_edges() > 0


@pytest.mark.asyncio
async def test_multi_cycle_exploration(
    mock_nli, mock_embedder, mock_llm_factory, mock_inquiry_llm
):
    kg = KnowledgeGraph()

    compiled = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=3,
    )

    initial_state = {
        "current_concept": "attention mechanism",
        "perspectives": [],
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }

    result = await compiled.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": "test-multi"}},
    )

    assert result["cycle_count"] == 3
    assert len(result["history"]) == 3
    assert kg.graph.number_of_nodes() > 1
