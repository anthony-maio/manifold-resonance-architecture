import pytest
from unittest.mock import patch, MagicMock
import torch
from src.mra.models.nli import NLIModel


@pytest.fixture
def mock_nli():
    with patch("src.mra.models.nli.AutoModelForSequenceClassification") as mock_model_cls, \
         patch("src.mra.models.nli.AutoTokenizer") as mock_tok_cls:
        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {"input_ids": torch.tensor([[0, 1, 2]]), "attention_mask": torch.tensor([[1, 1, 1]])}
        mock_tok_cls.from_pretrained.return_value = mock_tokenizer

        # Mock model: outputs logits for [entailment, neutral, contradiction]
        mock_model = MagicMock()
        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[2.0, 0.5, -1.0]])  # Strong entailment
        mock_model.return_value = mock_output
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model_cls.from_pretrained.return_value = mock_model

        yield NLIModel("fake-model")


def test_nli_predict_returns_three_labels(mock_nli):
    result = mock_nli.predict("The sky is blue", "The sky has color")
    assert "entailment" in result
    assert "neutral" in result
    assert "contradiction" in result


def test_nli_probabilities_sum_to_one(mock_nli):
    result = mock_nli.predict("The sky is blue", "The sky has color")
    total = result["entailment"] + result["neutral"] + result["contradiction"]
    assert abs(total - 1.0) < 1e-5


def test_nli_predict_batch(mock_nli):
    pairs = [
        ("The sky is blue", "The sky has color"),
        ("Cats are animals", "Cats are vehicles"),
    ]
    results = mock_nli.predict_batch(pairs)
    assert len(results) == 2
    assert all("contradiction" in r for r in results)
