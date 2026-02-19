import pytest
from unittest.mock import MagicMock
from src.mra.nodes.dissonance import (
    generate_pairs,
    calculate_dissonance,
    dissonance_node,
)


def test_generate_pairs_count(sample_perspectives):
    pairs = generate_pairs(sample_perspectives)
    # 5 choose 2 = 10 pairs
    assert len(pairs) == 10


def test_generate_pairs_no_self_pairs(sample_perspectives):
    pairs = generate_pairs(sample_perspectives)
    for a, b in pairs:
        assert a["lens"] != b["lens"]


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


async def test_calculate_dissonance(sample_perspectives, mock_nli, mock_embedder):
    pairs = await calculate_dissonance(sample_perspectives, mock_nli, mock_embedder)
    assert len(pairs) == 10
    assert all("nli_contradiction" in p for p in pairs)
    assert all("cosine_similarity" in p for p in pairs)
    assert all("lens_a" in p and "lens_b" in p for p in pairs)


async def test_dissonance_node(sample_perspectives, mock_nli, mock_embedder):
    state = {
        "perspectives": sample_perspectives,
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "history": [],
    }
    result = await dissonance_node(state, nli=mock_nli, embedder=mock_embedder)
    assert len(result["dissonance_pairs"]) == 10
    assert result["stress_score"] > 0
