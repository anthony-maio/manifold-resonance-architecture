import pytest
import numpy as np
from src.mra.manifold.vector_store import VectorStore


@pytest.fixture
def store():
    vs = VectorStore(dimension=384)
    rng = np.random.default_rng(42)
    for concept in ["transformers", "attention", "ssm", "rlhf"]:
        vec = rng.standard_normal(384).astype(np.float32)
        vs.add(concept, vec)
    return vs


def test_add_and_count(store):
    assert len(store.concepts) == 4
    assert store.index.ntotal == 4


def test_search_returns_results(store):
    query = np.random.randn(384).astype(np.float32)
    results = store.search(query, k=2)
    assert len(results) == 2
    assert all(isinstance(r, tuple) and len(r) == 2 for r in results)


def test_search_returns_concept_names(store):
    query = np.random.randn(384).astype(np.float32)
    results = store.search(query, k=3)
    names = [r[0] for r in results]
    assert all(n in ["transformers", "attention", "ssm", "rlhf"] for n in names)


def test_save_load(store, tmp_path):
    store.save(tmp_path)
    loaded = VectorStore(dimension=384)
    loaded.load(tmp_path)
    assert loaded.index.ntotal == 4
    assert loaded.concepts == store.concepts
