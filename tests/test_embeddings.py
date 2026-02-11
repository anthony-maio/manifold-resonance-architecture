import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.mra.models.embeddings import EmbeddingModel


@pytest.fixture
def mock_embedding_model():
    with patch("src.mra.models.embeddings.SentenceTransformer") as mock_cls:
        mock_st = MagicMock()
        # Return 384-dim vectors (MiniLM dimension)
        mock_st.encode.side_effect = lambda texts, **kw: np.random.randn(
            len(texts) if isinstance(texts, list) else 1, 384
        ).astype(np.float32)
        mock_st.get_sentence_embedding_dimension.return_value = 384
        mock_cls.return_value = mock_st
        yield EmbeddingModel("fake-model")


def test_encode_returns_numpy(mock_embedding_model):
    result = mock_embedding_model.encode(["hello world"])
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 384)


def test_encode_batch(mock_embedding_model):
    result = mock_embedding_model.encode(["hello", "world", "test"])
    assert result.shape == (3, 384)


def test_cosine_similarity_range(mock_embedding_model):
    sim = mock_embedding_model.cosine_similarity("hello", "world")
    assert -1.0 <= sim <= 1.0
