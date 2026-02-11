from src.mra.state import Perspective, DissonancePair, ConceptResult


def test_perspective_creation():
    p = Perspective(
        lens="orthodox",
        claim="Test claim",
        reasoning="Test reasoning",
        confidence=0.8,
    )
    assert p.lens == "orthodox"
    assert p.confidence == 0.8


def test_dissonance_pair_defaults():
    dp = DissonancePair(
        lens_a="orthodox",
        lens_b="skeptic",
        nli_contradiction=0.8,
        nli_entailment=0.1,
        nli_neutral=0.1,
        cosine_similarity=0.6,
    )
    assert dp.jsd is None


def test_concept_result_with_perspectives():
    p = Perspective(lens="orthodox", claim="c", reasoning="r", confidence=0.5)
    result = ConceptResult(
        concept="transformers",
        perspectives=[p],
        dissonance_pairs=[],
        stress_score=0.5,
        timestamp="2026-02-11T00:00:00",
    )
    assert result.concept == "transformers"
    assert len(result.perspectives) == 1
