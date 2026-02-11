from datetime import datetime, timezone
from typing import Any
from langchain_core.messages import HumanMessage
from src.mra.manifold.knowledge_graph import KnowledgeGraph


def update_manifold(
    kg: KnowledgeGraph,
    concept: str,
    perspectives: list[dict],
    dissonance_pairs: list[dict],
    stress_score: float,
) -> None:
    kg.add_concept(
        concept,
        stress_score=stress_score,
        exploration_count=kg.graph.nodes[concept].get("exploration_count", 0) + 1
        if concept in kg.graph
        else 1,
        last_explored=datetime.now(timezone.utc).isoformat(),
    )

    for pair in dissonance_pairs:
        if pair["nli_contradiction"] > 0.5:
            rel_type = "contradicts"
        elif pair.get("nli_entailment", 0) > 0.5:
            rel_type = "supports"
        else:
            rel_type = "elaborates"

        # Create sub-concept nodes from lens perspectives
        node_a = f"{concept}:{pair['lens_a']}"
        node_b = f"{concept}:{pair['lens_b']}"
        for node in [node_a, node_b]:
            if node not in kg.graph:
                kg.add_concept(node, stress_score=pair.get("stress_score", 0.0))
        kg.add_relationship(
            node_a,
            node_b,
            rel_type=rel_type,
            weight=pair["nli_contradiction"],
        )
        # Connect sub-concepts to main concept
        for node in [node_a, node_b]:
            if not kg.graph.has_edge(concept, node):
                kg.add_relationship(concept, node, "has_perspective")


INQUIRY_PROMPT = """You are analyzing epistemic tensions in the AI/ML field.

Concept: {concept}

The following dissonance was detected between perspectives:
{dissonance_summary}

Generate ONE specific follow-up question that would either:
1. Resolve the tension by identifying which perspective is better supported
2. Deepen the tension by revealing a more fundamental disagreement

Return ONLY the question, nothing else."""


async def generate_inquiry(
    concept: str,
    dissonance_pairs: list[dict],
    llm,
) -> str:
    top_pairs = sorted(
        dissonance_pairs,
        key=lambda p: p.get("stress_score", p.get("nli_contradiction", 0)),
        reverse=True,
    )[:3]

    summary_lines = []
    for p in top_pairs:
        summary_lines.append(
            f"- {p['lens_a']} vs {p['lens_b']}: "
            f"contradiction={p['nli_contradiction']:.2f}, "
            f"similarity={p['cosine_similarity']:.2f}"
        )
    dissonance_summary = "\n".join(summary_lines)

    prompt = INQUIRY_PROMPT.format(
        concept=concept, dissonance_summary=dissonance_summary
    )
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    return response.content.strip()


async def prioritizer_node(
    state: dict[str, Any],
    kg: KnowledgeGraph | None = None,
    llm=None,
) -> dict:
    update_manifold(
        kg,
        state["current_concept"],
        state["perspectives"],
        state["dissonance_pairs"],
        state["stress_score"],
    )

    inquiry = await generate_inquiry(
        state["current_concept"],
        state["dissonance_pairs"],
        llm,
    )

    history_entry = {
        "concept": state["current_concept"],
        "stress_score": state["stress_score"],
        "inquiry": inquiry,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "num_deep_tensions": sum(
            1 for p in state["dissonance_pairs"] if p.get("is_deep_tension")
        ),
    }

    return {
        "inquiry": inquiry,
        "current_concept": inquiry,  # Next cycle explores the inquiry
        "manifold_updated": True,
        "cycle_count": state["cycle_count"] + 1,
        "history": [history_entry],
    }
