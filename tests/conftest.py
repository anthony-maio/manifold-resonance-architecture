import pytest
from unittest.mock import AsyncMock, MagicMock


@pytest.fixture
def sample_perspectives():
    return [
        {
            "lens": "orthodox",
            "claim": "Transformers are the dominant architecture for NLP.",
            "reasoning": "Since 2017, attention-based models have consistently achieved SOTA results across all major NLP benchmarks. The scaling laws show predictable improvement.",
            "confidence": 0.9,
        },
        {
            "lens": "skeptic",
            "claim": "Transformer dominance may be an artifact of benchmark design.",
            "reasoning": "Most NLP benchmarks reward pattern matching over genuine understanding. Transformers excel at the former but the latter remains unproven. We may be optimizing for the wrong metric.",
            "confidence": 0.7,
        },
        {
            "lens": "reformer",
            "claim": "State-space models will surpass transformers for long-context tasks.",
            "reasoning": "Mamba and similar SSMs achieve linear scaling with sequence length. As real-world tasks demand longer contexts, quadratic attention becomes untenable. The architecture shift is already underway.",
            "confidence": 0.6,
        },
        {
            "lens": "bridger",
            "claim": "Transformer attention mirrors selective attention in neuroscience.",
            "reasoning": "The attention mechanism parallels the brain's ability to focus on salient information while suppressing noise. This connection suggests transformers accidentally discovered a biological principle, which may explain their effectiveness.",
            "confidence": 0.5,
        },
        {
            "lens": "empiricist",
            "claim": "Evidence for transformer reasoning is weaker than commonly claimed.",
            "reasoning": "Controlled experiments show transformers fail at systematic generalization and novel reasoning. High benchmark scores reflect memorization of training distribution, not genuine cognitive capability.",
            "confidence": 0.8,
        },
    ]


@pytest.fixture
def sample_dissonance_pairs():
    return [
        {
            "lens_a": "orthodox",
            "lens_b": "skeptic",
            "nli_contradiction": 0.85,
            "nli_entailment": 0.05,
            "nli_neutral": 0.10,
            "cosine_similarity": 0.72,
            "jsd": 0.45,
        },
        {
            "lens_a": "orthodox",
            "lens_b": "reformer",
            "nli_contradiction": 0.70,
            "nli_entailment": 0.10,
            "nli_neutral": 0.20,
            "cosine_similarity": 0.55,
            "jsd": 0.38,
        },
        {
            "lens_a": "orthodox",
            "lens_b": "empiricist",
            "nli_contradiction": 0.90,
            "nli_entailment": 0.02,
            "nli_neutral": 0.08,
            "cosine_similarity": 0.78,
            "jsd": 0.52,
        },
    ]


@pytest.fixture
def mock_llm_factory():
    """Returns a factory that produces mock LLMs with configurable responses."""
    def factory(responses: list[str]):
        call_count = 0
        async def mock_factory(temperature: float):
            nonlocal call_count
            mock = AsyncMock()
            if call_count < len(responses):
                mock.ainvoke.return_value = MagicMock(content=responses[call_count])
            else:
                mock.ainvoke.return_value = MagicMock(content=responses[-1])
            call_count += 1
            return mock
        return mock_factory
    return factory
