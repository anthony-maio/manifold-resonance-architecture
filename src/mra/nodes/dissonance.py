from itertools import combinations
from typing import Any
from src.mra.scoring import compute_stress_score, aggregate_stress
from src.mra.models.jsd import compute_pair_jsd


def generate_pairs(perspectives: list[dict]) -> list[tuple[dict, dict]]:
    return list(combinations(perspectives, 2))


async def calculate_dissonance(
    perspectives: list[dict],
    nli,
    embedder,
    concept: str = "",
    jsd_llm=None,
) -> list[dict]:
    pairs = generate_pairs(perspectives)
    results = []
    for a, b in pairs:
        nli_result = nli.predict(a["claim"], b["claim"])
        cosine_sim = embedder.cosine_similarity(a["reasoning"], b["reasoning"])

        jsd = None
        if jsd_llm is not None and concept:
            jsd = await compute_pair_jsd(jsd_llm, concept, a["claim"], b["claim"])

        score, is_deep = compute_stress_score(
            nli_contradiction=nli_result["contradiction"],
            cosine_similarity=cosine_sim,
            jsd=jsd,
        )
        results.append({
            "lens_a": a["lens"],
            "lens_b": b["lens"],
            "nli_contradiction": nli_result["contradiction"],
            "nli_entailment": nli_result["entailment"],
            "nli_neutral": nli_result["neutral"],
            "cosine_similarity": cosine_sim,
            "jsd": jsd,
            "stress_score": score,
            "is_deep_tension": is_deep,
        })
    return results


async def dissonance_node(
    state: dict[str, Any],
    nli=None,
    embedder=None,
    jsd_llm=None,
) -> dict:
    pairs = await calculate_dissonance(
        state["perspectives"],
        nli,
        embedder,
        concept=state.get("current_concept", ""),
        jsd_llm=jsd_llm,
    )
    stress = aggregate_stress(pairs)
    return {
        "dissonance_pairs": pairs,
        "stress_score": stress,
    }
