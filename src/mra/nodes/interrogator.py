import json
from typing import Any, Callable
from langchain_core.messages import SystemMessage, HumanMessage

LENSES = [
    {
        "name": "orthodox",
        "system": (
            "You are a mainstream ML researcher defending the consensus view "
            "on this topic. Present the established understanding, citing "
            "widely-accepted results and standard references."
        ),
        "temperature": 0.3,
    },
    {
        "name": "skeptic",
        "system": (
            "You are a rigorous scientific critic. Find the weakest assumptions, "
            "unstated dependencies, and potential failure modes in how this topic "
            "is understood. Challenge what others take for granted."
        ),
        "temperature": 0.4,
    },
    {
        "name": "reformer",
        "system": (
            "You are proposing an alternative framework that challenges the "
            "standard approach to this topic. What would a fundamentally "
            "different perspective look like? Be bold and specific."
        ),
        "temperature": 0.7,
    },
    {
        "name": "bridger",
        "system": (
            "You connect this concept to adjacent fields. What parallels exist "
            "in neuroscience, philosophy, complex systems, or other domains? "
            "What insights can we import from these connections?"
        ),
        "temperature": 0.8,
    },
    {
        "name": "empiricist",
        "system": (
            "You only trust reproducible experimental results. What does the "
            "evidence actually show about this topic vs. what is commonly "
            "assumed? Where are the gaps between claims and data?"
        ),
        "temperature": 0.3,
    },
]

PERSPECTIVE_PROMPT = """Analyze the following concept from your assigned perspective.

Concept: {concept}

Respond with ONLY a JSON object (no markdown, no extra text):
{{
    "claim": "Your core position in one sentence",
    "reasoning": "Your argument in 2-3 sentences",
    "confidence": 0.X
}}"""


async def interrogate(
    concept: str,
    llm_factory: Callable,
) -> list[dict]:
    perspectives = []
    for lens in LENSES:
        llm = llm_factory(lens["temperature"])
        messages = [
            SystemMessage(content=lens["system"]),
            HumanMessage(content=PERSPECTIVE_PROMPT.format(concept=concept)),
        ]
        response = await llm.ainvoke(messages)
        parsed = json.loads(response.content)
        perspectives.append({
            "lens": lens["name"],
            "claim": parsed["claim"],
            "reasoning": parsed["reasoning"],
            "confidence": parsed["confidence"],
        })
    return perspectives


async def interrogator_node(
    state: dict[str, Any],
    llm_factory: Callable | None = None,
) -> dict:
    perspectives = await interrogate(state["current_concept"], llm_factory)
    return {"perspectives": perspectives}
