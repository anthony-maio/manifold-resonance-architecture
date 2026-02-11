import faiss
import numpy as np
from pathlib import Path


class VectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.concepts: list[str] = []

    def add(self, concept: str, embedding: np.ndarray) -> None:
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        self.index.add(embedding.reshape(1, -1).astype(np.float32))
        self.concepts.append(concept)

    def search(
        self, query_embedding: np.ndarray, k: int = 5
    ) -> list[tuple[str, float]]:
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(
            query_embedding.reshape(1, -1).astype(np.float32), k
        )
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.concepts):
                results.append((self.concepts[idx], float(dist)))
        return results

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "vectors.faiss"))
        with open(path / "concepts.txt", "w") as f:
            f.write("\n".join(self.concepts))

    def load(self, path: Path) -> None:
        path = Path(path)
        self.index = faiss.read_index(str(path / "vectors.faiss"))
        with open(path / "concepts.txt") as f:
            self.concepts = [line for line in f.read().strip().split("\n") if line]
