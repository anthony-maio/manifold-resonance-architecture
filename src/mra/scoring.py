from __future__ import annotations
from src.mra.config import MRAConfig


def compute_stress_score(
    nli_contradiction: float,
    cosine_similarity: float,
    jsd: float | None,
    config: MRAConfig | None = None,
) -> tuple[float, bool]:
    if config is None:
        config = MRAConfig()

    jsd_value = jsd if jsd is not None else 0.0
    jsd_weight = config.jsd_weight if jsd is not None else 0.0
    total_weight = config.nli_weight + config.cosine_weight + jsd_weight

    raw_score = (
        config.nli_weight * nli_contradiction
        + config.cosine_weight * (1.0 - cosine_similarity)
        + jsd_weight * jsd_value
    ) / total_weight

    is_deep_tension = (
        nli_contradiction >= config.deep_tension_contradiction_threshold
        and cosine_similarity >= config.deep_tension_similarity_threshold
    )

    final_score = raw_score * config.deep_tension_multiplier if is_deep_tension else raw_score
    return min(final_score, 1.0), is_deep_tension


def aggregate_stress(
    pairs: list[dict],
    config: MRAConfig | None = None,
) -> float:
    if not pairs:
        return 0.0
    scores = []
    for pair in pairs:
        score, _ = compute_stress_score(
            pair["nli_contradiction"],
            pair["cosine_similarity"],
            pair.get("jsd"),
            config,
        )
        scores.append(score)
    return sum(scores) / len(scores)
