from src.mra.scoring import compute_stress_score, compute_stress_score_ttt, aggregate_stress
from src.mra.config import MRAConfig
from src.mra.ttt import TTTScoringLayer


def test_compute_stress_basic():
    score, is_deep = compute_stress_score(
        nli_contradiction=0.8,
        cosine_similarity=0.3,
        jsd=0.5,
    )
    # 0.5*0.8 + 0.3*(1-0.3) + 0.2*0.5 = 0.4 + 0.21 + 0.1 = 0.71
    assert abs(score - 0.71) < 0.01
    assert is_deep is False  # cosine 0.3 < threshold 0.6


def test_deep_tension_multiplier():
    score, is_deep = compute_stress_score(
        nli_contradiction=0.85,
        cosine_similarity=0.75,
        jsd=0.5,
    )
    # Raw: 0.5*0.85 + 0.3*(1-0.75) + 0.2*0.5 = 0.425 + 0.075 + 0.1 = 0.6
    # Deep tension: 0.85 >= 0.7 AND 0.75 >= 0.6 -> multiply by 1.5
    # Final: 0.6 * 1.5 = 0.9
    assert is_deep is True
    assert abs(score - 0.9) < 0.01


def test_score_capped_at_one():
    score, _ = compute_stress_score(
        nli_contradiction=1.0,
        cosine_similarity=0.9,
        jsd=1.0,
    )
    assert score <= 1.0


def test_no_jsd_redistributes_weights():
    score, _ = compute_stress_score(
        nli_contradiction=0.8,
        cosine_similarity=0.4,
        jsd=None,
    )
    # Without JSD: (0.5*0.8 + 0.3*0.6) / (0.5+0.3) = (0.4+0.18)/0.8 = 0.725
    assert abs(score - 0.725) < 0.01


def test_aggregate_stress(sample_dissonance_pairs):
    score = aggregate_stress(sample_dissonance_pairs)
    assert 0.0 <= score <= 1.0


def test_aggregate_stress_empty():
    assert aggregate_stress([]) == 0.0


def test_compute_stress_score_ttt_basic():
    ttt = TTTScoringLayer(base_weights=[0.5, 0.3, 0.2])
    score, is_deep, contributions = compute_stress_score_ttt(
        nli_contradiction=0.8,
        cosine_similarity=0.3,
        jsd=0.5,
        ttt_layer=ttt,
    )
    # With unadapted TTT, weights should be ~[0.5, 0.3, 0.2]
    # So result should be close to standard scoring
    assert abs(score - 0.71) < 0.02
    assert is_deep is False
    assert "nli_contribution" in contributions


def test_compute_stress_score_ttt_returns_contributions():
    ttt = TTTScoringLayer(base_weights=[0.5, 0.3, 0.2])
    _, _, contributions = compute_stress_score_ttt(
        nli_contradiction=0.8,
        cosine_similarity=0.4,
        jsd=0.3,
        ttt_layer=ttt,
    )
    assert contributions["nli_contribution"] > 0
    assert contributions["cosine_contribution"] > 0
    assert contributions["jsd_contribution"] > 0


def test_compute_stress_score_ttt_deep_tension():
    ttt = TTTScoringLayer(base_weights=[0.5, 0.3, 0.2])
    score, is_deep, _ = compute_stress_score_ttt(
        nli_contradiction=0.85,
        cosine_similarity=0.75,
        jsd=0.5,
        ttt_layer=ttt,
    )
    assert is_deep is True
    assert score > 0.6
