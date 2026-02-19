from typing import Any, Callable
from functools import partial
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from src.mra.state import MRAState
from src.mra.nodes.interrogator import interrogator_node
from src.mra.nodes.dissonance import dissonance_node
from src.mra.nodes.prioritizer import prioritizer_node
from src.mra.manifold.knowledge_graph import KnowledgeGraph


def should_continue(state: dict[str, Any], max_cycles: int = 5) -> str:
    if state["cycle_count"] >= max_cycles:
        return "end"
    return "continue"


def build_graph(
    nli,
    embedder,
    kg: KnowledgeGraph,
    llm_factory: Callable,
    inquiry_llm,
    jsd_llm=None,
    max_cycles: int = 5,
):
    graph = StateGraph(MRAState)

    # Bind dependencies to node functions
    async def _interrogate(state):
        return await interrogator_node(state, llm_factory=llm_factory)

    async def _dissonance(state):
        return await dissonance_node(state, nli=nli, embedder=embedder, jsd_llm=jsd_llm)

    async def _prioritize(state):
        return await prioritizer_node(state, kg=kg, llm=inquiry_llm)

    graph.add_node("interrogate", _interrogate)
    graph.add_node("calculate_dissonance", _dissonance)
    graph.add_node("prioritize", _prioritize)

    graph.add_edge(START, "interrogate")
    graph.add_edge("interrogate", "calculate_dissonance")
    graph.add_edge("calculate_dissonance", "prioritize")

    graph.add_conditional_edges(
        "prioritize",
        partial(should_continue, max_cycles=max_cycles),
        {"continue": "interrogate", "end": END},
    )

    return graph.compile(checkpointer=MemorySaver())
