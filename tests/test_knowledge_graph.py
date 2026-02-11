import pytest
from pathlib import Path
from src.mra.manifold.knowledge_graph import KnowledgeGraph


@pytest.fixture
def kg():
    g = KnowledgeGraph()
    g.add_concept("transformers", stress_score=0.8, exploration_count=3)
    g.add_concept("attention", stress_score=0.3, exploration_count=5)
    g.add_concept("ssm", stress_score=0.9, exploration_count=1)
    g.add_concept("rlhf", stress_score=0.6, exploration_count=2)
    g.add_relationship("transformers", "attention", "supports", weight=0.9)
    g.add_relationship("transformers", "ssm", "contradicts", weight=0.7)
    g.add_relationship("transformers", "rlhf", "elaborates", weight=0.5)
    return g


def test_add_concept(kg):
    assert "transformers" in kg.graph
    assert kg.graph.nodes["transformers"]["stress_score"] == 0.8


def test_add_relationship(kg):
    edge = kg.graph.edges["transformers", "attention"]
    assert edge["rel_type"] == "supports"


def test_stress_centrality(kg):
    sc = kg.get_stress_centrality("transformers")
    assert sc > 0  # Has 3 connections and high stress


def test_bridge_score(kg):
    bs = kg.get_bridge_score("transformers")
    assert bs >= 0  # Hub node should have some betweenness


def test_void_proximity_isolated():
    g = KnowledgeGraph()
    g.add_concept("orphan", stress_score=0.5)
    assert g.get_void_proximity("orphan") == 1.0


def test_void_proximity_connected(kg):
    vp = kg.get_void_proximity("attention")
    assert 0.0 <= vp <= 1.0


def test_save_load(kg, tmp_path):
    save_path = tmp_path / "test_graph.pkl"
    kg.save(save_path)
    loaded = KnowledgeGraph()
    loaded.load(save_path)
    assert "transformers" in loaded.graph
    assert loaded.graph.nodes["transformers"]["stress_score"] == 0.8


def test_get_priority_score(kg):
    score = kg.get_priority_score("transformers")
    assert score > 0


def test_get_top_concepts(kg):
    top = kg.get_top_concepts(k=2)
    assert len(top) == 2
    assert all(isinstance(t, tuple) and len(t) == 2 for t in top)
