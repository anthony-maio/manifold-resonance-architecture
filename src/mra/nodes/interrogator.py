import json
import re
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


def _parse_perspective(text: str) -> dict:
    """Parse JSON from model output, handling markdown fences and extra text."""
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass

    # Find first { ... } block
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        try:
            return json.loads(brace.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: construct from raw text
    return {
        "claim": text[:200].strip(),
        "reasoning": text.strip(),
        "confidence": 0.5,
    }


async def interrogate(
    concept: str,
    llm_factory: Callable,
    max_retries: int = 2,
) -> list[dict]:
    perspectives = []
    for lens in LENSES:
        llm = llm_factory(lens["temperature"])
        messages = [
            SystemMessage(content=lens["system"]),
            HumanMessage(content=PERSPECTIVE_PROMPT.format(concept=concept)),
        ]
        parsed = None
        for attempt in range(max_retries + 1):
            response = await llm.ainvoke(messages)
            parsed = _parse_perspective(response.content)
            if "claim" in parsed and "reasoning" in parsed:
                break

        perspectives.append({
            "lens": lens["name"],
            "claim": parsed.get("claim", ""),
            "reasoning": parsed.get("reasoning", ""),
            "confidence": float(parsed.get("confidence", 0.5)),
        })
    return perspectives


async def interrogator_node(
    state: dict[str, Any],
    llm_factory: Callable | None = None,
) -> dict:
    perspectives = await interrogate(state["current_concept"], llm_factory)
    return {"perspectives": perspectives}
