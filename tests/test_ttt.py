import pytest
import numpy as np
from src.mra.ttt import TTTScoringLayer


@pytest.fixture
def ttt_layer():
    return TTTScoringLayer(
        base_weights=[0.5, 0.3, 0.2],
        rank=4,
        inner_lr=0.01,
    )


def test_initial_weights_match_base(ttt_layer):
    weights = ttt_layer.get_weights()
    expected = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(weights, expected, atol=0.05)


def test_weights_sum_to_one(ttt_layer):
    weights = ttt_layer.get_weights()
    assert abs(weights.sum() - 1.0) < 1e-6


def test_adapt_changes_weights(ttt_layer):
    initial = ttt_layer.get_weights().copy()
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.3, "jsd_contribution": 0.1, "utility": 0.8},
        {"nli_contribution": 0.85, "cosine_contribution": 0.2, "jsd_contribution": 0.15, "utility": 0.7},
    ]
    ttt_layer.adapt(signals)
    adapted = ttt_layer.get_weights()
    assert not np.allclose(initial, adapted, atol=1e-6)
    assert abs(adapted.sum() - 1.0) < 1e-6


def test_adapt_increases_useful_channel(ttt_layer):
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.1, "jsd_contribution": 0.1, "utility": 0.9},
    ] * 10
    ttt_layer.adapt(signals)
    adapted = ttt_layer.get_weights()
    assert adapted[0] > 0.5  # NLI weight should increase


def test_reset_returns_to_base(ttt_layer):
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.1, "jsd_contribution": 0.1, "utility": 0.9},
    ] * 5
    ttt_layer.adapt(signals)
    ttt_layer.reset()
    weights = ttt_layer.get_weights()
    expected = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(weights, expected, atol=0.05)


def test_dual_form_parallel_computation(ttt_layer):
    signals = [
        {"nli_contribution": 0.8, "cosine_contribution": 0.5, "jsd_contribution": 0.3, "utility": 0.7},
        {"nli_contribution": 0.6, "cosine_contribution": 0.7, "jsd_contribution": 0.4, "utility": 0.5},
        {"nli_contribution": 0.9, "cosine_contribution": 0.2, "jsd_contribution": 0.6, "utility": 0.8},
    ]
    ttt_layer.adapt(signals)
    dual_weights = ttt_layer.get_weights().copy()
    ttt_layer.reset()
    for s in signals:
        ttt_layer.adapt([s])
    sequential_weights = ttt_layer.get_weights()
    # Dual form should be in the same ballpark as sequential
    np.testing.assert_allclose(dual_weights, sequential_weights, atol=0.1)
