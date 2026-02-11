import pickle
from pathlib import Path
import networkx as nx


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.Graph()

    def add_concept(self, concept: str, **attrs) -> None:
        self.graph.add_node(concept, **attrs)

    def add_relationship(
        self, concept_a: str, concept_b: str, rel_type: str, **attrs
    ) -> None:
        self.graph.add_edge(concept_a, concept_b, rel_type=rel_type, **attrs)

    def get_stress_centrality(self, concept: str) -> float:
        if concept not in self.graph or self.graph.number_of_nodes() < 2:
            return 0.0
        centrality = nx.degree_centrality(self.graph)
        stress = self.graph.nodes[concept].get("stress_score", 0.0)
        return stress * centrality.get(concept, 0.0)

    def get_bridge_score(self, concept: str) -> float:
        if concept not in self.graph or self.graph.number_of_nodes() < 2:
            return 0.0
        betweenness = nx.betweenness_centrality(self.graph)
        return betweenness.get(concept, 0.0)

    def get_void_proximity(self, concept: str) -> float:
        if concept not in self.graph or self.graph.degree(concept) == 0:
            return 1.0
        neighbors = list(self.graph.neighbors(concept))
        avg_neighbor_degree = sum(
            self.graph.degree(n) for n in neighbors
        ) / len(neighbors)
        max_degree = max(d for _, d in self.graph.degree())
        return 1.0 - (avg_neighbor_degree / max(max_degree, 1))

    def get_priority_score(self, concept: str) -> float:
        stress = self.graph.nodes[concept].get("stress_score", 0.0)
        centrality = self.get_stress_centrality(concept)
        bridge = self.get_bridge_score(concept)
        void = self.get_void_proximity(concept)
        return stress * (0.4 * centrality + 0.3 * bridge + 0.3 * void)

    def get_top_concepts(self, k: int = 3) -> list[tuple[str, float]]:
        scores = [
            (node, self.get_priority_score(node))
            for node in self.graph.nodes
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.graph = pickle.load(f)
