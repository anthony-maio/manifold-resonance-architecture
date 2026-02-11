import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from src.mra.nodes.interrogator import interrogate, LENSES, interrogator_node


def _make_llm_response(lens_name):
    return json.dumps({
        "claim": f"Test claim from {lens_name}",
        "reasoning": f"Test reasoning from {lens_name} perspective.",
        "confidence": 0.7,
    })


@pytest.fixture
def mock_llm_factory():
    call_idx = 0
    def factory(temperature: float):
        nonlocal call_idx
        lens = LENSES[call_idx % len(LENSES)]
        mock = AsyncMock()
        mock.ainvoke.return_value = MagicMock(
            content=_make_llm_response(lens["name"])
        )
        call_idx += 1
        return mock
    return factory


def test_lenses_count():
    assert len(LENSES) == 5


def test_lens_names():
    names = {l["name"] for l in LENSES}
    assert names == {"orthodox", "skeptic", "reformer", "bridger", "empiricist"}


@pytest.mark.asyncio
async def test_interrogate_returns_five_perspectives(mock_llm_factory):
    perspectives = await interrogate("transformers", mock_llm_factory)
    assert len(perspectives) == 5
    assert all("claim" in p for p in perspectives)
    assert all("reasoning" in p for p in perspectives)
    assert all("confidence" in p for p in perspectives)
    assert all("lens" in p for p in perspectives)


@pytest.mark.asyncio
async def test_interrogate_lens_names(mock_llm_factory):
    perspectives = await interrogate("transformers", mock_llm_factory)
    lens_names = {p["lens"] for p in perspectives}
    assert lens_names == {"orthodox", "skeptic", "reformer", "bridger", "empiricist"}


@pytest.mark.asyncio
async def test_interrogator_node(mock_llm_factory):
    state = {"current_concept": "transformers", "perspectives": [], "history": []}
    result = await interrogator_node(state, llm_factory=mock_llm_factory)
    assert len(result["perspectives"]) == 5
