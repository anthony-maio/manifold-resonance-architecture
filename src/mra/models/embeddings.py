import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True)

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        embeddings = self.encode([text_a, text_b])
        a, b = embeddings[0], embeddings[1]
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return float(sim)
