import pytest
import math
from unittest.mock import AsyncMock, MagicMock
from src.mra.models.jsd import compute_jsd, compute_pair_jsd, collect_logprobs


def test_compute_jsd_identical_distributions():
    dist = [{"a": 0.7, "b": 0.3}]
    result = compute_jsd(dist, dist)
    assert result is not None
    assert result < 0.01  # Identical distributions -> JSD ~ 0


def test_compute_jsd_different_distributions():
    dist_a = [{"a": 0.9, "b": 0.1}]
    dist_b = [{"a": 0.1, "b": 0.9}]
    result = compute_jsd(dist_a, dist_b)
    assert result is not None
    assert result > 0.3  # Very different distributions -> high JSD


def test_compute_jsd_empty_returns_none():
    assert compute_jsd([], [{"a": 0.5}]) is None
    assert compute_jsd([{"a": 0.5}], []) is None
    assert compute_jsd([], []) is None


def test_compute_jsd_multiple_positions():
    dist_a = [{"a": 0.8, "b": 0.2}, {"x": 0.6, "y": 0.4}]
    dist_b = [{"a": 0.2, "b": 0.8}, {"x": 0.4, "y": 0.6}]
    result = compute_jsd(dist_a, dist_b)
    assert result is not None
    assert 0.0 < result < 1.0


def test_compute_jsd_partial_vocabulary():
    """Distributions with different token sets get aligned."""
    dist_a = [{"a": 0.9, "b": 0.1}]
    dist_b = [{"b": 0.3, "c": 0.7}]
    result = compute_jsd(dist_a, dist_b)
    assert result is not None
    assert result > 0.0


def test_compute_jsd_bounded():
    """JSD is bounded [0, ln(2)] ~ [0, 0.693]. Squared JSD bounded [0, ~0.48]."""
    dist_a = [{"a": 1.0}] * 10
    dist_b = [{"b": 1.0}] * 10
    result = compute_jsd(dist_a, dist_b)
    assert result is not None
    assert result <= 1.0


async def test_compute_pair_jsd_with_mock_llm():
    mock_llm = AsyncMock()
    mock_response = MagicMock()
    mock_response.response_metadata = {
        "logprobs": {
            "content": [
                {
                    "top_logprobs": [
                        {"token": "the", "logprob": math.log(0.6)},
                        {"token": "a", "logprob": math.log(0.3)},
                        {"token": "an", "logprob": math.log(0.1)},
                    ]
                },
                {
                    "top_logprobs": [
                        {"token": "model", "logprob": math.log(0.7)},
                        {"token": "system", "logprob": math.log(0.2)},
                        {"token": "approach", "logprob": math.log(0.1)},
                    ]
                },
            ]
        }
    }
    mock_llm.ainvoke.return_value = mock_response

    result = await compute_pair_jsd(mock_llm, "transformers", "claim A", "claim B")
    # Same response for both calls -> JSD should be ~0
    assert result is not None
    assert result < 0.01


async def test_compute_pair_jsd_handles_error():
    mock_llm = AsyncMock()
    mock_llm.ainvoke.side_effect = Exception("connection refused")
    result = await compute_pair_jsd(mock_llm, "test", "a", "b")
    assert result is None
