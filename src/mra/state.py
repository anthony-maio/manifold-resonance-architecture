from __future__ import annotations
from typing import TypedDict, Annotated, Optional
from operator import add
from pydantic import BaseModel


# --- Pydantic models for validated data ---

class Perspective(BaseModel):
    lens: str
    claim: str
    reasoning: str
    confidence: float


class DissonancePair(BaseModel):
    lens_a: str
    lens_b: str
    nli_contradiction: float
    nli_entailment: float
    nli_neutral: float
    cosine_similarity: float
    jsd: Optional[float] = None


class ConceptResult(BaseModel):
    concept: str
    perspectives: list[Perspective]
    dissonance_pairs: list[DissonancePair]
    stress_score: float
    inquiry: Optional[str] = None
    timestamp: str


# --- LangGraph state (TypedDict for graph compatibility) ---

class MRAState(TypedDict):
    current_concept: str
    perspectives: list[dict]
    dissonance_pairs: list[dict]
    stress_score: float
    inquiry: str
    manifold_updated: bool
    cycle_count: int
    history: Annotated[list[dict], add]
