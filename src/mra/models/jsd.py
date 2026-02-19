"""Jensen-Shannon Divergence computation over vLLM logprobs.

Prompts the model with two opposing framings of a concept, collects
token-level probability distributions, and computes JSD to detect
sub-linguistic disagreement — model uncertainty at the distribution level.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.spatial.distance import jensenshannon
from langchain_core.messages import HumanMessage


FRAMING_PROMPT = """Consider the following claim about {concept}:

"{claim}"

Continue this line of reasoning with a single paragraph."""


async def collect_logprobs(llm, concept: str, claim: str) -> list[dict[str, float]]:
    """Prompt the model and collect per-token probability distributions.

    Returns a list of dicts mapping token -> probability for each generated token.
    """
    prompt = FRAMING_PROMPT.format(concept=concept, claim=claim)
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    token_distributions = []
    gen = getattr(response, "response_metadata", {})
    logprobs_data = gen.get("logprobs", {})
    content_logprobs = logprobs_data.get("content", [])

    for token_info in content_logprobs:
        top_logprobs = token_info.get("top_logprobs", [])
        if not top_logprobs:
            continue
        dist = {}
        for entry in top_logprobs:
            token = entry.get("token", "")
            logprob = entry.get("logprob", -100.0)
            dist[token] = math.exp(logprob)
        token_distributions.append(dist)

    return token_distributions


def compute_jsd(
    dist_a: list[dict[str, float]],
    dist_b: list[dict[str, float]],
) -> float | None:
    """Compute JSD between two sequences of token distributions.

    Aligns distributions to a shared vocabulary at each position,
    then averages per-position JSD values.
    """
    if not dist_a or not dist_b:
        return None

    n_positions = min(len(dist_a), len(dist_b))
    if n_positions == 0:
        return None

    jsd_values = []
    for i in range(n_positions):
        da, db = dist_a[i], dist_b[i]
        # Build shared vocabulary
        vocab = sorted(set(da.keys()) | set(db.keys()))
        if len(vocab) < 2:
            continue

        vec_a = np.array([da.get(t, 1e-10) for t in vocab], dtype=np.float64)
        vec_b = np.array([db.get(t, 1e-10) for t in vocab], dtype=np.float64)

        # Normalize to valid probability distributions
        vec_a = vec_a / vec_a.sum()
        vec_b = vec_b / vec_b.sum()

        jsd_val = jensenshannon(vec_a, vec_b) ** 2  # scipy returns sqrt(JSD)
        jsd_values.append(jsd_val)

    if not jsd_values:
        return None

    return float(np.mean(jsd_values))


async def compute_pair_jsd(
    llm,
    concept: str,
    claim_a: str,
    claim_b: str,
) -> float | None:
    """Compute JSD for a single claim pair.

    Prompts the model with each claim and compares the resulting
    token-level distributions.
    """
    try:
        dist_a = await collect_logprobs(llm, concept, claim_a)
        dist_b = await collect_logprobs(llm, concept, claim_b)
        return compute_jsd(dist_a, dist_b)
    except Exception:
        return None
