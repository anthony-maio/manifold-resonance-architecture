# MRA Curiosity Engine Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a LangGraph-based curiosity engine that interrogates AI/ML for epistemic tensions using forced-divergent prompting, multi-channel dissonance detection, and graph-topology priority ranking.

**Architecture:** Three-node LangGraph StateGraph (Divergent Interrogator -> Dissonance Calculator -> Inquiry Prioritizer) with vLLM serving Mistral 7B, DeBERTa for NLI, SBERT for embeddings, NetworkX + FAISS for the knowledge manifold, and Streamlit for visualization.

**Tech Stack:** Python 3.10+, LangGraph, langchain-openai, transformers, sentence-transformers, faiss-cpu, NetworkX, Streamlit, Plotly, Matplotlib, scipy, pydantic

---

## Phase 1: Foundation

### Task 1: Project Scaffold

**Files:**
- Create: `pyproject.toml`
- Create: `src/mra/__init__.py`
- Create: `src/mra/nodes/__init__.py`
- Create: `src/mra/manifold/__init__.py`
- Create: `src/mra/models/__init__.py`
- Create: `app/__init__.py`
- Create: `app/views/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `outputs/.gitkeep`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "manifold-resonance-architecture"
version = "0.1.0"
description = "Curiosity engine that interrogates AI/ML for epistemic tensions"
requires-python = ">=3.10"
dependencies = [
    "langgraph>=0.2.0",
    "langchain-openai>=0.2.0",
    "transformers>=4.40.0",
    "sentence-transformers>=3.0.0",
    "faiss-cpu>=1.8.0",
    "networkx>=3.2",
    "streamlit>=1.38.0",
    "plotly>=5.22.0",
    "matplotlib>=3.9.0",
    "scipy>=1.13.0",
    "pydantic>=2.7.0",
    "pydantic-settings>=2.3.0",
    "torch>=2.3.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2.0",
    "pytest-asyncio>=0.23.0",
    "pytest-cov>=5.0.0",
]

[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.backends._legacy:_Backend"

[tool.setuptools.packages.find]
where = ["."]
include = ["src*", "app*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

**Step 2: Create all __init__.py files and directories**

Create empty `__init__.py` files at all paths listed above. Create `outputs/figures/.gitkeep` and `outputs/manifolds/.gitkeep`.

**Step 3: Create tests/conftest.py with shared fixtures**

```python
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
```

**Step 4: Install dependencies**

Run: `pip install -e ".[dev]"`

**Step 5: Verify pytest works**

Run: `pytest --co`
Expected: "no tests ran" (collected 0 items)

**Step 6: Commit**

```bash
git add pyproject.toml src/ app/ tests/ outputs/
git commit -m "feat: project scaffold with dependencies and test fixtures"
```

---

### Task 2: Config and Data Models

**Files:**
- Create: `src/mra/config.py`
- Create: `src/mra/state.py`
- Create: `tests/test_config.py`
- Create: `tests/test_state.py`

**Step 1: Write the failing tests**

`tests/test_config.py`:
```python
from src.mra.config import MRAConfig


def test_default_config():
    config = MRAConfig()
    assert config.vllm_base_url == "http://localhost:8000/v1"
    assert config.nli_weight + config.cosine_weight + config.jsd_weight == 1.0


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("MRA_VLLM_BASE_URL", "http://gpu-box:8000/v1")
    config = MRAConfig()
    assert config.vllm_base_url == "http://gpu-box:8000/v1"


def test_stress_weights_sum_to_one():
    config = MRAConfig()
    total = config.nli_weight + config.cosine_weight + config.jsd_weight
    assert abs(total - 1.0) < 1e-6
```

`tests/test_state.py`:
```python
from src.mra.state import Perspective, DissonancePair, ConceptResult


def test_perspective_creation():
    p = Perspective(
        lens="orthodox",
        claim="Test claim",
        reasoning="Test reasoning",
        confidence=0.8,
    )
    assert p.lens == "orthodox"
    assert p.confidence == 0.8


def test_dissonance_pair_defaults():
    dp = DissonancePair(
        lens_a="orthodox",
        lens_b="skeptic",
        nli_contradiction=0.8,
        nli_entailment=0.1,
        nli_neutral=0.1,
        cosine_similarity=0.6,
    )
    assert dp.jsd is None


def test_concept_result_with_perspectives():
    p = Perspective(lens="orthodox", claim="c", reasoning="r", confidence=0.5)
    result = ConceptResult(
        concept="transformers",
        perspectives=[p],
        dissonance_pairs=[],
        stress_score=0.5,
        timestamp="2026-02-11T00:00:00",
    )
    assert result.concept == "transformers"
    assert len(result.perspectives) == 1
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_config.py tests/test_state.py -v`
Expected: FAIL (modules don't exist)

**Step 3: Write config.py**

```python
from pathlib import Path
from pydantic_settings import BaseSettings


class MRAConfig(BaseSettings):
    model_config = {"env_prefix": "MRA_"}

    # vLLM
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = "mistralai/Mistral-7B-Instruct-v0.3"

    # HF models
    nli_model: str = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Stress score weights (must sum to 1.0)
    nli_weight: float = 0.5
    cosine_weight: float = 0.3
    jsd_weight: float = 0.2

    # Deep tension thresholds
    deep_tension_contradiction_threshold: float = 0.7
    deep_tension_similarity_threshold: float = 0.6
    deep_tension_multiplier: float = 1.5

    # Exploration
    top_k_inquiries: int = 3
    exploration_depth: int = 5

    # Storage
    manifold_dir: Path = Path("outputs/manifolds")
    figures_dir: Path = Path("outputs/figures")
```

**Step 4: Write state.py**

```python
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
```

**Step 5: Run tests to verify they pass**

Run: `pytest tests/test_config.py tests/test_state.py -v`
Expected: All PASS

**Step 6: Commit**

```bash
git add src/mra/config.py src/mra/state.py tests/test_config.py tests/test_state.py
git commit -m "feat: add config and state models"
```

---

### Task 3: Scoring Module

**Files:**
- Create: `src/mra/scoring.py`
- Create: `tests/test_scoring.py`

**Step 1: Write the failing tests**

`tests/test_scoring.py`:
```python
from src.mra.scoring import compute_stress_score, aggregate_stress
from src.mra.config import MRAConfig


def test_compute_stress_basic():
    score, is_deep = compute_stress_score(
        nli_contradiction=0.8,
        cosine_similarity=0.3,
        jsd=0.5,
    )
    # 0.5*0.8 + 0.3*(1-0.3) + 0.2*0.5 = 0.4 + 0.21 + 0.1 = 0.71
    assert abs(score - 0.71) < 0.01
    assert is_deep is False  # cosine 0.3 < threshold 0.6


def test_deep_tension_multiplier():
    score, is_deep = compute_stress_score(
        nli_contradiction=0.85,
        cosine_similarity=0.75,
        jsd=0.5,
    )
    # Raw: 0.5*0.85 + 0.3*(1-0.75) + 0.2*0.5 = 0.425 + 0.075 + 0.1 = 0.6
    # Deep tension: 0.85 >= 0.7 AND 0.75 >= 0.6 -> multiply by 1.5
    # Final: 0.6 * 1.5 = 0.9
    assert is_deep is True
    assert abs(score - 0.9) < 0.01


def test_score_capped_at_one():
    score, _ = compute_stress_score(
        nli_contradiction=1.0,
        cosine_similarity=0.9,
        jsd=1.0,
    )
    assert score <= 1.0


def test_no_jsd_redistributes_weights():
    score, _ = compute_stress_score(
        nli_contradiction=0.8,
        cosine_similarity=0.4,
        jsd=None,
    )
    # Without JSD: (0.5*0.8 + 0.3*0.6) / (0.5+0.3) = (0.4+0.18)/0.8 = 0.725
    assert abs(score - 0.725) < 0.01


def test_aggregate_stress(sample_dissonance_pairs):
    score = aggregate_stress(sample_dissonance_pairs)
    assert 0.0 <= score <= 1.0


def test_aggregate_stress_empty():
    assert aggregate_stress([]) == 0.0
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_scoring.py -v`
Expected: FAIL

**Step 3: Write scoring.py**

```python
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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_scoring.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/scoring.py tests/test_scoring.py
git commit -m "feat: add epistemic stress scoring with deep-tension detection"
```

---

## Phase 2: Model Clients

### Task 4: vLLM Client

**Files:**
- Create: `src/mra/models/vllm_client.py`
- Create: `tests/test_vllm_client.py`

**Step 1: Write the failing tests**

`tests/test_vllm_client.py`:
```python
from src.mra.models.vllm_client import create_llm
from src.mra.config import MRAConfig


def test_create_llm_returns_chat_openai():
    config = MRAConfig()
    llm = create_llm(config)
    assert llm.model_name == config.vllm_model
    assert llm.openai_api_base == config.vllm_base_url


def test_create_llm_custom_temperature():
    config = MRAConfig()
    llm = create_llm(config, temperature=0.3)
    assert llm.temperature == 0.3


def test_create_llm_with_logprobs():
    config = MRAConfig()
    llm = create_llm(config, logprobs=True, top_logprobs=5)
    extra = llm.model_kwargs
    assert extra.get("logprobs") is True
    assert extra.get("top_logprobs") == 5
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vllm_client.py -v`
Expected: FAIL

**Step 3: Write vllm_client.py**

```python
from langchain_openai import ChatOpenAI
from src.mra.config import MRAConfig


def create_llm(
    config: MRAConfig,
    temperature: float = 0.7,
    logprobs: bool = False,
    top_logprobs: int | None = None,
) -> ChatOpenAI:
    kwargs = {}
    if logprobs:
        kwargs["logprobs"] = True
        if top_logprobs is not None:
            kwargs["top_logprobs"] = top_logprobs

    return ChatOpenAI(
        base_url=config.vllm_base_url,
        model=config.vllm_model,
        api_key="not-needed",
        temperature=temperature,
        model_kwargs=kwargs,
    )
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vllm_client.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/models/vllm_client.py tests/test_vllm_client.py
git commit -m "feat: add vLLM client wrapper with logprobs support"
```

---

### Task 5: NLI Model Wrapper

**Files:**
- Create: `src/mra/models/nli.py`
- Create: `tests/test_nli.py`

**Step 1: Write the failing tests**

`tests/test_nli.py`:
```python
import pytest
from unittest.mock import patch, MagicMock
import torch
from src.mra.models.nli import NLIModel


@pytest.fixture
def mock_nli():
    with patch("src.mra.models.nli.AutoModelForSequenceClassification") as mock_model_cls, \
         patch("src.mra.models.nli.AutoTokenizer") as mock_tok_cls:
        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {"input_ids": torch.tensor([[0, 1, 2]]), "attention_mask": torch.tensor([[1, 1, 1]])}
        mock_tok_cls.from_pretrained.return_value = mock_tokenizer

        # Mock model: outputs logits for [entailment, neutral, contradiction]
        mock_model = MagicMock()
        mock_output = MagicMock()
        mock_output.logits = torch.tensor([[2.0, 0.5, -1.0]])  # Strong entailment
        mock_model.return_value = mock_output
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model_cls.from_pretrained.return_value = mock_model

        yield NLIModel("fake-model")


def test_nli_predict_returns_three_labels(mock_nli):
    result = mock_nli.predict("The sky is blue", "The sky has color")
    assert "entailment" in result
    assert "neutral" in result
    assert "contradiction" in result


def test_nli_probabilities_sum_to_one(mock_nli):
    result = mock_nli.predict("The sky is blue", "The sky has color")
    total = result["entailment"] + result["neutral"] + result["contradiction"]
    assert abs(total - 1.0) < 1e-5


def test_nli_predict_batch(mock_nli):
    pairs = [
        ("The sky is blue", "The sky has color"),
        ("Cats are animals", "Cats are vehicles"),
    ]
    results = mock_nli.predict_batch(pairs)
    assert len(results) == 2
    assert all("contradiction" in r for r in results)
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_nli.py -v`
Expected: FAIL

**Step 3: Write nli.py**

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class NLIModel:
    LABELS = ["entailment", "neutral", "contradiction"]

    def __init__(self, model_name: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.eval()
        self.model.to(self.device)

    def predict(self, premise: str, hypothesis: str) -> dict[str, float]:
        inputs = self.tokenizer(
            premise, hypothesis, truncation=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = self.model(**inputs)
        probs = torch.softmax(output.logits[0], dim=-1).cpu().tolist()
        return dict(zip(self.LABELS, probs))

    def predict_batch(
        self, pairs: list[tuple[str, str]]
    ) -> list[dict[str, float]]:
        return [self.predict(p, h) for p, h in pairs]
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_nli.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/models/nli.py tests/test_nli.py
git commit -m "feat: add DeBERTa NLI model wrapper"
```

---

### Task 6: Embedding Model Wrapper

**Files:**
- Create: `src/mra/models/embeddings.py`
- Create: `tests/test_embeddings.py`

**Step 1: Write the failing tests**

`tests/test_embeddings.py`:
```python
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from src.mra.models.embeddings import EmbeddingModel


@pytest.fixture
def mock_embedding_model():
    with patch("src.mra.models.embeddings.SentenceTransformer") as mock_cls:
        mock_st = MagicMock()
        # Return 384-dim vectors (MiniLM dimension)
        mock_st.encode.side_effect = lambda texts, **kw: np.random.randn(
            len(texts) if isinstance(texts, list) else 1, 384
        ).astype(np.float32)
        mock_cls.return_value = mock_st
        yield EmbeddingModel("fake-model")


def test_encode_returns_numpy(mock_embedding_model):
    result = mock_embedding_model.encode(["hello world"])
    assert isinstance(result, np.ndarray)
    assert result.shape == (1, 384)


def test_encode_batch(mock_embedding_model):
    result = mock_embedding_model.encode(["hello", "world", "test"])
    assert result.shape == (3, 384)


def test_cosine_similarity_range(mock_embedding_model):
    sim = mock_embedding_model.cosine_similarity("hello", "world")
    assert -1.0 <= sim <= 1.0
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_embeddings.py -v`
Expected: FAIL

**Step 3: Write embeddings.py**

```python
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, convert_to_numpy=True)

    def cosine_similarity(self, text_a: str, text_b: str) -> float:
        embeddings = self.encode([text_a, text_b])
        a, b = embeddings[0], embeddings[1]
        sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        return float(sim)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_embeddings.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/models/embeddings.py tests/test_embeddings.py
git commit -m "feat: add SBERT embedding model wrapper"
```

---

## Phase 3: Knowledge Manifold

### Task 7: Knowledge Graph

**Files:**
- Create: `src/mra/manifold/knowledge_graph.py`
- Create: `tests/test_knowledge_graph.py`

**Step 1: Write the failing tests**

`tests/test_knowledge_graph.py`:
```python
import pytest
from pathlib import Path
from src.mra.manifold.knowledge_graph import KnowledgeGraph


@pytest.fixture
def kg():
    g = KnowledgeGraph()
    g.add_concept("transformers", stress_score=0.8, exploration_count=3)
    g.add_concept("attention", stress_score=0.3, exploration_count=5)
    g.add_concept("ssm", stress_score=0.9, exploration_count=1)
    g.add_concept("rlhf", stress_score=0.6, exploration_count=2)
    g.add_relationship("transformers", "attention", "supports", weight=0.9)
    g.add_relationship("transformers", "ssm", "contradicts", weight=0.7)
    g.add_relationship("transformers", "rlhf", "elaborates", weight=0.5)
    return g


def test_add_concept(kg):
    assert "transformers" in kg.graph
    assert kg.graph.nodes["transformers"]["stress_score"] == 0.8


def test_add_relationship(kg):
    edge = kg.graph.edges["transformers", "attention"]
    assert edge["rel_type"] == "supports"


def test_stress_centrality(kg):
    sc = kg.get_stress_centrality("transformers")
    assert sc > 0  # Has 3 connections and high stress


def test_bridge_score(kg):
    bs = kg.get_bridge_score("transformers")
    assert bs >= 0  # Hub node should have some betweenness


def test_void_proximity_isolated():
    g = KnowledgeGraph()
    g.add_concept("orphan", stress_score=0.5)
    assert g.get_void_proximity("orphan") == 1.0


def test_void_proximity_connected(kg):
    vp = kg.get_void_proximity("attention")
    assert 0.0 <= vp <= 1.0


def test_save_load(kg, tmp_path):
    save_path = tmp_path / "test_graph.pkl"
    kg.save(save_path)
    loaded = KnowledgeGraph()
    loaded.load(save_path)
    assert "transformers" in loaded.graph
    assert loaded.graph.nodes["transformers"]["stress_score"] == 0.8


def test_get_priority_score(kg):
    score = kg.get_priority_score("transformers")
    assert score > 0


def test_get_top_concepts(kg):
    top = kg.get_top_concepts(k=2)
    assert len(top) == 2
    assert all(isinstance(t, tuple) and len(t) == 2 for t in top)
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_knowledge_graph.py -v`
Expected: FAIL

**Step 3: Write knowledge_graph.py**

```python
import pickle
from pathlib import Path
import networkx as nx


class KnowledgeGraph:
    def __init__(self):
        self.graph = nx.Graph()

    def add_concept(self, concept: str, **attrs) -> None:
        self.graph.add_node(concept, **attrs)

    def add_relationship(
        self, concept_a: str, concept_b: str, rel_type: str, **attrs
    ) -> None:
        self.graph.add_edge(concept_a, concept_b, rel_type=rel_type, **attrs)

    def get_stress_centrality(self, concept: str) -> float:
        if concept not in self.graph or self.graph.number_of_nodes() < 2:
            return 0.0
        centrality = nx.degree_centrality(self.graph)
        stress = self.graph.nodes[concept].get("stress_score", 0.0)
        return stress * centrality.get(concept, 0.0)

    def get_bridge_score(self, concept: str) -> float:
        if concept not in self.graph or self.graph.number_of_nodes() < 2:
            return 0.0
        betweenness = nx.betweenness_centrality(self.graph)
        return betweenness.get(concept, 0.0)

    def get_void_proximity(self, concept: str) -> float:
        if concept not in self.graph or self.graph.degree(concept) == 0:
            return 1.0
        neighbors = list(self.graph.neighbors(concept))
        avg_neighbor_degree = sum(
            self.graph.degree(n) for n in neighbors
        ) / len(neighbors)
        max_degree = max(d for _, d in self.graph.degree())
        return 1.0 - (avg_neighbor_degree / max(max_degree, 1))

    def get_priority_score(self, concept: str) -> float:
        stress = self.graph.nodes[concept].get("stress_score", 0.0)
        centrality = self.get_stress_centrality(concept)
        bridge = self.get_bridge_score(concept)
        void = self.get_void_proximity(concept)
        return stress * (0.4 * centrality + 0.3 * bridge + 0.3 * void)

    def get_top_concepts(self, k: int = 3) -> list[tuple[str, float]]:
        scores = [
            (node, self.get_priority_score(node))
            for node in self.graph.nodes
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.graph, f)

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            self.graph = pickle.load(f)
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_knowledge_graph.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/manifold/knowledge_graph.py tests/test_knowledge_graph.py
git commit -m "feat: add knowledge graph with topology-based priority ranking"
```

---

### Task 8: Vector Store

**Files:**
- Create: `src/mra/manifold/vector_store.py`
- Create: `tests/test_vector_store.py`

**Step 1: Write the failing tests**

`tests/test_vector_store.py`:
```python
import pytest
import numpy as np
from src.mra.manifold.vector_store import VectorStore


@pytest.fixture
def store():
    vs = VectorStore(dimension=384)
    rng = np.random.default_rng(42)
    for concept in ["transformers", "attention", "ssm", "rlhf"]:
        vec = rng.standard_normal(384).astype(np.float32)
        vs.add(concept, vec)
    return vs


def test_add_and_count(store):
    assert len(store.concepts) == 4
    assert store.index.ntotal == 4


def test_search_returns_results(store):
    query = np.random.randn(384).astype(np.float32)
    results = store.search(query, k=2)
    assert len(results) == 2
    assert all(isinstance(r, tuple) and len(r) == 2 for r in results)


def test_search_returns_concept_names(store):
    query = np.random.randn(384).astype(np.float32)
    results = store.search(query, k=3)
    names = [r[0] for r in results]
    assert all(n in ["transformers", "attention", "ssm", "rlhf"] for n in names)


def test_save_load(store, tmp_path):
    store.save(tmp_path)
    loaded = VectorStore(dimension=384)
    loaded.load(tmp_path)
    assert loaded.index.ntotal == 4
    assert loaded.concepts == store.concepts
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_vector_store.py -v`
Expected: FAIL

**Step 3: Write vector_store.py**

```python
import faiss
import numpy as np
from pathlib import Path


class VectorStore:
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.concepts: list[str] = []

    def add(self, concept: str, embedding: np.ndarray) -> None:
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        self.index.add(embedding.reshape(1, -1).astype(np.float32))
        self.concepts.append(concept)

    def search(
        self, query_embedding: np.ndarray, k: int = 5
    ) -> list[tuple[str, float]]:
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(
            query_embedding.reshape(1, -1).astype(np.float32), k
        )
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.concepts):
                results.append((self.concepts[idx], float(dist)))
        return results

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "vectors.faiss"))
        with open(path / "concepts.txt", "w") as f:
            f.write("\n".join(self.concepts))

    def load(self, path: Path) -> None:
        path = Path(path)
        self.index = faiss.read_index(str(path / "vectors.faiss"))
        with open(path / "concepts.txt") as f:
            self.concepts = [line for line in f.read().strip().split("\n") if line]
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_vector_store.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/manifold/vector_store.py tests/test_vector_store.py
git commit -m "feat: add FAISS vector store for knowledge manifold"
```

---

## Phase 4: Pipeline Nodes

### Task 9: Divergent Interrogator

**Files:**
- Create: `src/mra/nodes/interrogator.py`
- Create: `tests/test_interrogator.py`

**Step 1: Write the failing tests**

`tests/test_interrogator.py`:
```python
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
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_interrogator.py -v`
Expected: FAIL

**Step 3: Write interrogator.py**

```python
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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_interrogator.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/nodes/interrogator.py tests/test_interrogator.py
git commit -m "feat: add divergent interrogator with 5 epistemic lenses"
```

---

### Task 10: Dissonance Calculator

**Files:**
- Create: `src/mra/nodes/dissonance.py`
- Create: `tests/test_dissonance.py`

**Step 1: Write the failing tests**

`tests/test_dissonance.py`:
```python
import pytest
from unittest.mock import MagicMock
from src.mra.nodes.dissonance import (
    generate_pairs,
    calculate_dissonance,
    dissonance_node,
)


def test_generate_pairs_count(sample_perspectives):
    pairs = generate_pairs(sample_perspectives)
    # 5 choose 2 = 10 pairs
    assert len(pairs) == 10


def test_generate_pairs_no_self_pairs(sample_perspectives):
    pairs = generate_pairs(sample_perspectives)
    for a, b in pairs:
        assert a["lens"] != b["lens"]


@pytest.fixture
def mock_nli():
    nli = MagicMock()
    nli.predict.return_value = {
        "entailment": 0.1,
        "neutral": 0.2,
        "contradiction": 0.7,
    }
    return nli


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.cosine_similarity.return_value = 0.65
    return embedder


def test_calculate_dissonance(sample_perspectives, mock_nli, mock_embedder):
    pairs = calculate_dissonance(sample_perspectives, mock_nli, mock_embedder)
    assert len(pairs) == 10
    assert all("nli_contradiction" in p for p in pairs)
    assert all("cosine_similarity" in p for p in pairs)
    assert all("lens_a" in p and "lens_b" in p for p in pairs)


def test_dissonance_node(sample_perspectives, mock_nli, mock_embedder):
    state = {
        "perspectives": sample_perspectives,
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "history": [],
    }
    result = dissonance_node(state, nli=mock_nli, embedder=mock_embedder)
    assert len(result["dissonance_pairs"]) == 10
    assert result["stress_score"] > 0
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_dissonance.py -v`
Expected: FAIL

**Step 3: Write dissonance.py**

```python
from itertools import combinations
from typing import Any
from src.mra.scoring import compute_stress_score, aggregate_stress


def generate_pairs(perspectives: list[dict]) -> list[tuple[dict, dict]]:
    return list(combinations(perspectives, 2))


def calculate_dissonance(
    perspectives: list[dict],
    nli,
    embedder,
) -> list[dict]:
    pairs = generate_pairs(perspectives)
    results = []
    for a, b in pairs:
        nli_result = nli.predict(a["claim"], b["claim"])
        cosine_sim = embedder.cosine_similarity(a["reasoning"], b["reasoning"])
        score, is_deep = compute_stress_score(
            nli_contradiction=nli_result["contradiction"],
            cosine_similarity=cosine_sim,
            jsd=None,
        )
        results.append({
            "lens_a": a["lens"],
            "lens_b": b["lens"],
            "nli_contradiction": nli_result["contradiction"],
            "nli_entailment": nli_result["entailment"],
            "nli_neutral": nli_result["neutral"],
            "cosine_similarity": cosine_sim,
            "jsd": None,
            "stress_score": score,
            "is_deep_tension": is_deep,
        })
    return results


def dissonance_node(
    state: dict[str, Any],
    nli=None,
    embedder=None,
) -> dict:
    pairs = calculate_dissonance(state["perspectives"], nli, embedder)
    stress = aggregate_stress(pairs)
    return {
        "dissonance_pairs": pairs,
        "stress_score": stress,
    }
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dissonance.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/nodes/dissonance.py tests/test_dissonance.py
git commit -m "feat: add dissonance calculator with NLI + cosine + JSD channels"
```

---

### Task 11: Inquiry Prioritizer

**Files:**
- Create: `src/mra/nodes/prioritizer.py`
- Create: `tests/test_prioritizer.py`

**Step 1: Write the failing tests**

`tests/test_prioritizer.py`:
```python
import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from src.mra.nodes.prioritizer import (
    update_manifold,
    generate_inquiry,
    prioritizer_node,
)


@pytest.fixture
def kg():
    return KnowledgeGraph()


@pytest.fixture
def mock_inquiry_llm():
    mock = AsyncMock()
    mock.ainvoke.return_value = MagicMock(
        content="What specific evidence distinguishes transformer attention from biological selective attention mechanisms?"
    )
    return mock


def test_update_manifold(kg, sample_perspectives, sample_dissonance_pairs):
    update_manifold(kg, "transformers", sample_perspectives, sample_dissonance_pairs, 0.75)
    assert "transformers" in kg.graph
    assert kg.graph.nodes["transformers"]["stress_score"] == 0.75


def test_update_manifold_adds_edges(kg, sample_perspectives, sample_dissonance_pairs):
    update_manifold(kg, "transformers", sample_perspectives, sample_dissonance_pairs, 0.75)
    # Each perspective lens becomes a related concept node
    # Edges from main concept to related concepts based on dissonance pairs
    assert kg.graph.number_of_edges() > 0


@pytest.mark.asyncio
async def test_generate_inquiry(mock_inquiry_llm, sample_dissonance_pairs):
    inquiry = await generate_inquiry(
        "transformers", sample_dissonance_pairs, mock_inquiry_llm
    )
    assert isinstance(inquiry, str)
    assert len(inquiry) > 10


@pytest.mark.asyncio
async def test_prioritizer_node(
    kg, mock_inquiry_llm, sample_perspectives, sample_dissonance_pairs
):
    state = {
        "current_concept": "transformers",
        "perspectives": sample_perspectives,
        "dissonance_pairs": sample_dissonance_pairs,
        "stress_score": 0.75,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }
    result = await prioritizer_node(
        state, kg=kg, llm=mock_inquiry_llm
    )
    assert result["manifold_updated"] is True
    assert result["cycle_count"] == 1
    assert isinstance(result["inquiry"], str)
    assert len(result["history"]) == 1
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_prioritizer.py -v`
Expected: FAIL

**Step 3: Write prioritizer.py**

```python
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
        elif pair["nli_entailment"] > 0.5:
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
    # Find the highest-stress pair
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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_prioritizer.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/nodes/prioritizer.py tests/test_prioritizer.py
git commit -m "feat: add inquiry prioritizer with manifold updates and question generation"
```

---

## Phase 5: Orchestration

### Task 12: LangGraph StateGraph

**Files:**
- Create: `src/mra/graph.py`
- Create: `tests/test_graph.py`

**Step 1: Write the failing tests**

`tests/test_graph.py`:
```python
import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch
from src.mra.graph import build_graph, should_continue


def test_should_continue_within_depth():
    state = {"cycle_count": 2}
    assert should_continue(state, max_cycles=5) == "continue"


def test_should_continue_at_limit():
    state = {"cycle_count": 5}
    assert should_continue(state, max_cycles=5) == "end"


def test_should_continue_over_limit():
    state = {"cycle_count": 7}
    assert should_continue(state, max_cycles=5) == "end"


def test_build_graph_returns_compiled():
    mock_nli = MagicMock()
    mock_embedder = MagicMock()
    mock_kg = MagicMock()
    mock_llm_factory = MagicMock()
    mock_inquiry_llm = AsyncMock()

    graph = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=mock_kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=3,
    )
    assert graph is not None
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_graph.py -v`
Expected: FAIL

**Step 3: Write graph.py**

```python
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
    max_cycles: int = 5,
):
    graph = StateGraph(MRAState)

    # Bind dependencies to node functions
    async def _interrogate(state):
        return await interrogator_node(state, llm_factory=llm_factory)

    def _dissonance(state):
        return dissonance_node(state, nli=nli, embedder=embedder)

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
```

**Step 4: Run tests to verify they pass**

Run: `pytest tests/test_graph.py -v`
Expected: All PASS

**Step 5: Commit**

```bash
git add src/mra/graph.py tests/test_graph.py
git commit -m "feat: add LangGraph StateGraph with cyclic curiosity loop"
```

---

## Phase 6: Dashboard

### Task 13: Manifold Visualization View

**Files:**
- Create: `app/views/manifold_view.py`

**Step 1: Write manifold_view.py**

```python
import plotly.graph_objects as go
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

matplotlib.use("Agg")


def render_manifold_plotly(graph: nx.Graph) -> go.Figure:
    if graph.number_of_nodes() == 0:
        fig = go.Figure()
        fig.add_annotation(text="No concepts explored yet", showarrow=False)
        return fig

    pos = nx.spring_layout(graph, seed=42, k=2.0)

    # Edges
    edge_x, edge_y = [], []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.8, color="#888"),
        hoverinfo="none",
        mode="lines",
    )

    # Nodes
    node_x = [pos[n][0] for n in graph.nodes()]
    node_y = [pos[n][1] for n in graph.nodes()]
    stress_scores = [
        graph.nodes[n].get("stress_score", 0.0) for n in graph.nodes()
    ]
    labels = list(graph.nodes())

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        text=labels,
        textposition="top center",
        textfont=dict(size=9),
        marker=dict(
            size=12,
            color=stress_scores,
            colorscale=[[0, "#3b82f6"], [0.5, "#eab308"], [1, "#ef4444"]],
            colorbar=dict(title="Stress"),
            cmin=0,
            cmax=1,
            line=dict(width=1, color="#333"),
        ),
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title="Knowledge Manifold",
            showlegend=False,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor="white",
        ),
    )
    return fig


def export_manifold_matplotlib(
    graph: nx.Graph, path: Path, dpi: int = 300
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    if graph.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return

    pos = nx.spring_layout(graph, seed=42, k=2.0)
    stress = [graph.nodes[n].get("stress_score", 0.0) for n in graph.nodes()]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.3)
    nx.draw_networkx_nodes(
        graph, pos, ax=ax,
        node_color=stress, cmap=plt.cm.RdYlBu_r,
        vmin=0, vmax=1, node_size=300,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=7, font_family="serif")

    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlBu_r, norm=plt.Normalize(0, 1))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Epistemic Stress")
    ax.set_title("Knowledge Manifold", fontfamily="serif", fontsize=14)
    ax.axis("off")

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
```

**Step 2: Commit**

```bash
git add app/views/manifold_view.py
git commit -m "feat: add manifold visualization with Plotly and Matplotlib export"
```

---

### Task 14: Dissonance Heatmap View

**Files:**
- Create: `app/views/heatmap_view.py`

**Step 1: Write heatmap_view.py**

```python
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
from pathlib import Path

matplotlib.use("Agg")

LENS_ORDER = ["orthodox", "skeptic", "reformer", "bridger", "empiricist"]


def _build_matrix(dissonance_pairs: list[dict]) -> np.ndarray:
    n = len(LENS_ORDER)
    matrix = np.zeros((n, n))
    for pair in dissonance_pairs:
        i = LENS_ORDER.index(pair["lens_a"]) if pair["lens_a"] in LENS_ORDER else -1
        j = LENS_ORDER.index(pair["lens_b"]) if pair["lens_b"] in LENS_ORDER else -1
        if i >= 0 and j >= 0:
            matrix[i][j] = pair["nli_contradiction"]
            matrix[j][i] = pair["nli_contradiction"]
    return matrix


def render_heatmap_plotly(
    dissonance_pairs: list[dict], concept: str = ""
) -> go.Figure:
    matrix = _build_matrix(dissonance_pairs)

    # Mask lower triangle for cleaner look
    mask = np.triu(np.ones_like(matrix, dtype=bool), k=1)
    display = np.where(mask, matrix, np.nan)

    fig = go.Figure(data=go.Heatmap(
        z=display,
        x=LENS_ORDER,
        y=LENS_ORDER,
        colorscale=[[0, "#3b82f6"], [0.5, "#eab308"], [1, "#ef4444"]],
        zmin=0,
        zmax=1,
        colorbar=dict(title="Contradiction"),
        hoverongaps=False,
    ))
    fig.update_layout(
        title=f"Dissonance Heatmap: {concept}" if concept else "Dissonance Heatmap",
        xaxis_title="Lens",
        yaxis_title="Lens",
        yaxis_autorange="reversed",
    )
    return fig


def export_heatmap_matplotlib(
    dissonance_pairs: list[dict],
    path: Path,
    concept: str = "",
    dpi: int = 300,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    matrix = _build_matrix(dissonance_pairs)

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    mask = np.tril(np.ones_like(matrix, dtype=bool))
    masked = np.ma.array(matrix, mask=mask)

    im = ax.imshow(masked, cmap="RdYlBu_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(LENS_ORDER)))
    ax.set_yticks(range(len(LENS_ORDER)))
    ax.set_xticklabels(LENS_ORDER, rotation=45, ha="right", fontfamily="serif")
    ax.set_yticklabels(LENS_ORDER, fontfamily="serif")

    for i in range(len(LENS_ORDER)):
        for j in range(i + 1, len(LENS_ORDER)):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=9)

    plt.colorbar(im, ax=ax, label="NLI Contradiction Probability")
    title = f"Dissonance Heatmap: {concept}" if concept else "Dissonance Heatmap"
    ax.set_title(title, fontfamily="serif", fontsize=14)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
```

**Step 2: Commit**

```bash
git add app/views/heatmap_view.py
git commit -m "feat: add dissonance heatmap with Plotly and Matplotlib export"
```

---

### Task 15: Inquiry Stream View

**Files:**
- Create: `app/views/stream_view.py`

**Step 1: Write stream_view.py**

```python
import streamlit as st


def render_inquiry_stream(history: list[dict]) -> None:
    if not history:
        st.info("No exploration history yet. Seed a concept to begin.")
        return

    for i, entry in enumerate(reversed(history)):
        with st.container():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Cycle {len(history) - i}:** {entry['concept']}")
                st.markdown(f"*Inquiry:* {entry.get('inquiry', 'N/A')}")
            with col2:
                stress = entry.get("stress_score", 0)
                color = "#ef4444" if stress > 0.7 else "#eab308" if stress > 0.4 else "#3b82f6"
                st.markdown(
                    f"<div style='text-align:center'>"
                    f"<span style='font-size:2em;color:{color}'>{stress:.2f}</span>"
                    f"<br><small>stress</small></div>",
                    unsafe_allow_html=True,
                )
                tensions = entry.get("num_deep_tensions", 0)
                if tensions > 0:
                    st.markdown(f"**{tensions}** deep tensions")
            st.divider()
```

**Step 2: Commit**

```bash
git add app/views/stream_view.py
git commit -m "feat: add inquiry stream timeline view"
```

---

### Task 16: Main Dashboard + Export

**Files:**
- Create: `app/dashboard.py`
- Create: `app/export.py`

**Step 1: Write export.py**

```python
from pathlib import Path
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from app.views.manifold_view import export_manifold_matplotlib
from app.views.heatmap_view import export_heatmap_matplotlib


def export_all_figures(
    kg: KnowledgeGraph,
    dissonance_pairs: list[dict],
    concept: str,
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    manifold_path = output_dir / "manifold.png"
    export_manifold_matplotlib(kg.graph, manifold_path)
    paths.append(manifold_path)

    heatmap_path = output_dir / f"heatmap_{concept.replace(' ', '_')}.png"
    export_heatmap_matplotlib(dissonance_pairs, heatmap_path, concept=concept)
    paths.append(heatmap_path)

    return paths
```

**Step 2: Write dashboard.py**

```python
import streamlit as st
import asyncio
import json
from pathlib import Path
from src.mra.config import MRAConfig
from src.mra.graph import build_graph
from src.mra.models.vllm_client import create_llm
from src.mra.models.nli import NLIModel
from src.mra.models.embeddings import EmbeddingModel
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from src.mra.manifold.vector_store import VectorStore
from app.views.manifold_view import render_manifold_plotly
from app.views.heatmap_view import render_heatmap_plotly
from app.views.stream_view import render_inquiry_stream
from app.export import export_all_figures

st.set_page_config(page_title="MRA Curiosity Engine", layout="wide")
st.title("Manifold Resonance Architecture")
st.caption("Curiosity Engine - Epistemic Stress Monitor")


@st.cache_resource
def load_models():
    config = MRAConfig()
    nli = NLIModel(config.nli_model)
    embedder = EmbeddingModel(config.embedding_model)
    kg = KnowledgeGraph()
    vs = VectorStore(dimension=embedder.dimension)

    manifold_path = config.manifold_dir / "latest.pkl"
    if manifold_path.exists():
        kg.load(manifold_path)

    vs_path = config.manifold_dir / "vectors"
    if (vs_path / "vectors.faiss").exists():
        vs.load(vs_path)

    return config, nli, embedder, kg, vs


config, nli, embedder, kg, vs = load_models()

# Sidebar
with st.sidebar:
    st.header("Controls")
    seed_concept = st.text_input("Seed Concept", "transformer architecture")
    max_cycles = st.slider("Exploration Depth", 1, 20, config.exploration_depth)
    run_button = st.button("Start Exploration", type="primary")
    pause_button = st.button("Pause")

    st.divider()
    if st.button("Export for Paper"):
        if "history" in st.session_state and st.session_state.history:
            paths = export_all_figures(
                kg,
                st.session_state.get("dissonance_pairs", []),
                st.session_state.get("current_concept", seed_concept),
                config.figures_dir,
            )
            st.success(f"Exported {len(paths)} figures to {config.figures_dir}")

# Initialize session state
if "history" not in st.session_state:
    st.session_state.history = []
if "running" not in st.session_state:
    st.session_state.running = False

# Main content
tab1, tab2, tab3 = st.tabs(["Knowledge Manifold", "Dissonance Heatmap", "Inquiry Stream"])

with tab1:
    fig = render_manifold_plotly(kg.graph)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    pairs = st.session_state.get("dissonance_pairs", [])
    concept = st.session_state.get("current_concept", "")
    if pairs:
        fig = render_heatmap_plotly(pairs, concept=concept)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run an exploration to see dissonance data.")

with tab3:
    render_inquiry_stream(st.session_state.history)

# Run exploration
if run_button:
    st.session_state.running = True

    def llm_factory(temperature):
        return create_llm(config, temperature=temperature)

    inquiry_llm = create_llm(config, temperature=0.5)

    compiled = build_graph(
        nli=nli,
        embedder=embedder,
        kg=kg,
        llm_factory=llm_factory,
        inquiry_llm=inquiry_llm,
        max_cycles=max_cycles,
    )

    initial_state = {
        "current_concept": seed_concept,
        "perspectives": [],
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }

    with st.spinner("Exploring..."):
        result = asyncio.run(
            compiled.ainvoke(
                initial_state,
                config={"configurable": {"thread_id": "main"}},
            )
        )

    st.session_state.history = result.get("history", [])
    st.session_state.dissonance_pairs = result.get("dissonance_pairs", [])
    st.session_state.current_concept = result.get("current_concept", "")

    # Persist manifold
    config.manifold_dir.mkdir(parents=True, exist_ok=True)
    kg.save(config.manifold_dir / "latest.pkl")
    vs.save(config.manifold_dir / "vectors")

    st.session_state.running = False
    st.rerun()

if pause_button:
    st.session_state.running = False
```

**Step 3: Commit**

```bash
git add app/dashboard.py app/export.py
git commit -m "feat: add Streamlit dashboard with all views and export pipeline"
```

---

## Phase 7: Integration

### Task 17: End-to-End Integration Test

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

`tests/test_integration.py`:
```python
import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch
from src.mra.graph import build_graph
from src.mra.manifold.knowledge_graph import KnowledgeGraph
from src.mra.nodes.interrogator import LENSES


def _mock_perspective(lens_name):
    return json.dumps({
        "claim": f"Claim from {lens_name}",
        "reasoning": f"Reasoning from {lens_name} perspective on this topic.",
        "confidence": 0.7,
    })


@pytest.fixture
def mock_nli():
    nli = MagicMock()
    nli.predict.return_value = {
        "entailment": 0.1,
        "neutral": 0.2,
        "contradiction": 0.7,
    }
    return nli


@pytest.fixture
def mock_embedder():
    embedder = MagicMock()
    embedder.cosine_similarity.return_value = 0.65
    return embedder


@pytest.fixture
def mock_llm_factory():
    call_idx = 0
    def factory(temperature: float):
        nonlocal call_idx
        mock = AsyncMock()
        lens_name = LENSES[call_idx % len(LENSES)]["name"]
        mock.ainvoke.return_value = MagicMock(
            content=_mock_perspective(lens_name)
        )
        call_idx += 1
        return mock
    return factory


@pytest.fixture
def mock_inquiry_llm():
    mock = AsyncMock()
    mock.ainvoke.return_value = MagicMock(
        content="What evidence resolves this tension?"
    )
    return mock


@pytest.mark.asyncio
async def test_full_pipeline_single_cycle(
    mock_nli, mock_embedder, mock_llm_factory, mock_inquiry_llm
):
    kg = KnowledgeGraph()

    compiled = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=1,
    )

    initial_state = {
        "current_concept": "transformer architecture",
        "perspectives": [],
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }

    result = await compiled.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": "test"}},
    )

    # Verify pipeline completed
    assert result["cycle_count"] == 1
    assert result["manifold_updated"] is True
    assert len(result["perspectives"]) == 5
    assert len(result["dissonance_pairs"]) == 10
    assert result["stress_score"] > 0
    assert isinstance(result["inquiry"], str)
    assert len(result["history"]) == 1

    # Verify manifold was updated
    assert "transformer architecture" in kg.graph
    assert kg.graph.number_of_edges() > 0


@pytest.mark.asyncio
async def test_multi_cycle_exploration(
    mock_nli, mock_embedder, mock_llm_factory, mock_inquiry_llm
):
    kg = KnowledgeGraph()

    compiled = build_graph(
        nli=mock_nli,
        embedder=mock_embedder,
        kg=kg,
        llm_factory=mock_llm_factory,
        inquiry_llm=mock_inquiry_llm,
        max_cycles=3,
    )

    initial_state = {
        "current_concept": "attention mechanism",
        "perspectives": [],
        "dissonance_pairs": [],
        "stress_score": 0.0,
        "inquiry": "",
        "manifold_updated": False,
        "cycle_count": 0,
        "history": [],
    }

    result = await compiled.ainvoke(
        initial_state,
        config={"configurable": {"thread_id": "test-multi"}},
    )

    assert result["cycle_count"] == 3
    assert len(result["history"]) == 3
    assert kg.graph.number_of_nodes() > 1
```

**Step 2: Run integration tests**

Run: `pytest tests/test_integration.py -v`
Expected: All PASS

**Step 3: Run full test suite**

Run: `pytest tests/ -v --tb=short`
Expected: All tests PASS

**Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "feat: add end-to-end integration tests for full curiosity loop"
```

---

## Phase 5.5: TTT Metacognition Layer 1

### Task 12.5: TTT Adaptive Scoring

**Background:** Test-Time Training (TTT) adds fast weights θ_fast(x) that adapt during inference.
Instead of fixed scoring weights, the stress formula adapts based on observed dissonance patterns.

Standard: `stress = 0.5·nli + 0.3·(1-cos) + 0.2·jsd`
TTT:      `stress = w(x)·[nli, 1-cos, jsd]` where `w(x) = softmax(θ_fixed + A·B)`

Reference: "Learning to (Learn at Test Time): RNNs with Expressive Hidden States" (ICML 2024)

**Files:**
- Create: `src/mra/ttt.py`
- Create: `tests/test_ttt.py`
- Modify: `src/mra/scoring.py` (add TTT-aware scoring path)
- Modify: `src/mra/nodes/prioritizer.py` (feed adaptation signal back)

**Step 1: Write the failing tests**

`tests/test_ttt.py`:
```python
import pytest
import numpy as np
from src.mra.ttt import TTTScoringLayer


@pytest.fixture
def ttt_layer():
    return TTTScoringLayer(
        base_weights=[0.5, 0.3, 0.2],
        rank=4,
        inner_lr=0.01,
    )


def test_initial_weights_match_base(ttt_layer):
    weights = ttt_layer.get_weights()
    expected = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(weights, expected, atol=0.05)


def test_weights_sum_to_one(ttt_layer):
    weights = ttt_layer.get_weights()
    assert abs(weights.sum() - 1.0) < 1e-6


def test_adapt_changes_weights(ttt_layer):
    initial = ttt_layer.get_weights().copy()
    # Simulate: high NLI scores led to useful inquiries
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.3, "jsd_contribution": 0.1, "utility": 0.8},
        {"nli_contribution": 0.85, "cosine_contribution": 0.2, "jsd_contribution": 0.15, "utility": 0.7},
    ]
    ttt_layer.adapt(signals)
    adapted = ttt_layer.get_weights()
    # Weights should have shifted (not identical to initial)
    assert not np.allclose(initial, adapted, atol=1e-6)
    # But still sum to 1
    assert abs(adapted.sum() - 1.0) < 1e-6


def test_adapt_increases_useful_channel(ttt_layer):
    # Signal: NLI channel consistently produces high-utility scores
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.1, "jsd_contribution": 0.1, "utility": 0.9},
    ] * 10
    ttt_layer.adapt(signals)
    adapted = ttt_layer.get_weights()
    # NLI weight should increase relative to others
    assert adapted[0] > 0.5  # Was 0.5, should go up


def test_reset_returns_to_base(ttt_layer):
    signals = [
        {"nli_contribution": 0.9, "cosine_contribution": 0.1, "jsd_contribution": 0.1, "utility": 0.9},
    ] * 5
    ttt_layer.adapt(signals)
    ttt_layer.reset()
    weights = ttt_layer.get_weights()
    expected = np.array([0.5, 0.3, 0.2])
    np.testing.assert_allclose(weights, expected, atol=0.05)


def test_dual_form_parallel_computation(ttt_layer):
    # Verify dual form computes same result as sequential
    signals = [
        {"nli_contribution": 0.8, "cosine_contribution": 0.5, "jsd_contribution": 0.3, "utility": 0.7},
        {"nli_contribution": 0.6, "cosine_contribution": 0.7, "jsd_contribution": 0.4, "utility": 0.5},
        {"nli_contribution": 0.9, "cosine_contribution": 0.2, "jsd_contribution": 0.6, "utility": 0.8},
    ]
    # Adapt all at once (dual form)
    ttt_layer.adapt(signals)
    dual_weights = ttt_layer.get_weights().copy()

    # Reset and adapt one at a time (sequential)
    ttt_layer.reset()
    for s in signals:
        ttt_layer.adapt([s])
    sequential_weights = ttt_layer.get_weights()

    # Dual form should approximate sequential (not exact due to cumsum vs iterative)
    # but should be in the same ballpark
    np.testing.assert_allclose(dual_weights, sequential_weights, atol=0.1)
```

**Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ttt.py -v`
Expected: FAIL

**Step 3: Write ttt.py**

```python
import numpy as np
from scipy.special import softmax


class TTTScoringLayer:
    """Test-Time Training layer for adaptive stress scoring.

    Adapts scoring weights during inference using low-rank fast weights.
    y = f(x; θ_fixed, θ_fast(x)) where θ_fast updates via dual-form gradients.
    """

    def __init__(
        self,
        base_weights: list[float],
        rank: int = 4,
        inner_lr: float = 0.01,
    ):
        self.theta_fixed = np.array(base_weights, dtype=np.float64)
        self.n_weights = len(base_weights)
        self.rank = rank
        self.inner_lr = inner_lr

        # Low-rank fast weight matrices
        self.A = np.zeros((self.n_weights, rank))
        self.B = np.zeros((rank, self.n_weights))

    def get_weights(self) -> np.ndarray:
        """Return adapted weights: softmax(θ_fixed + A @ B diagonal)."""
        theta_fast = np.diag(self.A @ self.B)
        return softmax(self.theta_fixed + theta_fast)

    def adapt(self, signals: list[dict]) -> None:
        """Update fast weights using dual-form gradient computation.

        Each signal contains per-channel contributions and a utility score.
        The gradient pushes weights toward channels that correlated with utility.

        Dual form: W_t = W_0 + lr * Σ_{i<t} grad_i  (via cumsum for parallelism)
        """
        if not signals:
            return

        # Build gradient matrix: each row is a gradient from one observation
        grads = np.zeros((len(signals), self.n_weights))
        for i, sig in enumerate(signals):
            contributions = np.array([
                sig["nli_contribution"],
                sig["cosine_contribution"],
                sig["jsd_contribution"],
            ])
            utility = sig["utility"]
            # Gradient: push weight toward channels proportional to
            # (channel_contribution * utility)
            grads[i] = contributions * utility

        # Dual form: cumulative sum of gradients (parallel computation)
        cumulative_grads = np.cumsum(grads, axis=0)
        total_grad = cumulative_grads[-1]  # Final accumulated gradient

        # Low-rank update: A += lr * grad.reshape() @ B_pseudo_inv
        # Simplified: update A's first column with the gradient direction
        self.A[:, 0] += self.inner_lr * total_grad
        self.B[0, :] += self.inner_lr * total_grad

    def reset(self) -> None:
        """Reset fast weights to zero (return to base weights)."""
        self.A = np.zeros((self.n_weights, self.rank))
        self.B = np.zeros((self.rank, self.n_weights))
```

**Step 4: Modify scoring.py to support TTT**

Add to `src/mra/scoring.py`:
```python
def compute_stress_score_ttt(
    nli_contradiction: float,
    cosine_similarity: float,
    jsd: float | None,
    ttt_layer: "TTTScoringLayer",
) -> tuple[float, bool, dict]:
    """Compute stress score using TTT-adapted weights."""
    weights = ttt_layer.get_weights()
    jsd_value = jsd if jsd is not None else 0.0

    channels = np.array([
        nli_contradiction,
        1.0 - cosine_similarity,
        jsd_value,
    ])

    raw_score = float(np.dot(weights, channels))

    # Deep tension still uses fixed thresholds
    is_deep = (
        nli_contradiction >= 0.7
        and cosine_similarity >= 0.6
    )
    if is_deep:
        raw_score *= 1.5

    return min(raw_score, 1.0), is_deep, {
        "nli_contribution": nli_contradiction * weights[0],
        "cosine_contribution": (1.0 - cosine_similarity) * weights[1],
        "jsd_contribution": jsd_value * weights[2],
    }
```

**Step 5: Run tests to verify they pass**

Run: `pytest tests/test_ttt.py -v`
Expected: All PASS

**Step 6: Commit**

```bash
git add src/mra/ttt.py tests/test_ttt.py src/mra/scoring.py
git commit -m "feat: add TTT metacognition layer for adaptive stress scoring"
```

---

## Phase 8: TTT Layers 2 & 3 (Future)

### Task 18: TTT Lens Calibration (Layer 2)
Adapt lens temperatures and prompt emphasis based on which configurations produce useful dissonance per concept domain. Modifies `src/mra/nodes/interrogator.py`.

### Task 19: TTT-Mistral Integration (Layer 3)
Inject TTT layers between Mistral 7B transformer blocks for test-time metacognitive adaptation. Custom inference pipeline alongside vLLM. References: ttt-lm-pytorch.

---

## Summary

| Phase | Tasks | What It Builds |
|-------|-------|---------------|
| 1: Foundation | 1-3 | Scaffold, config, scoring |
| 2: Model Clients | 4-6 | vLLM, NLI, embeddings |
| 3: Knowledge Manifold | 7-8 | NetworkX graph, FAISS vectors |
| 4: Pipeline Nodes | 9-11 | Interrogator, Dissonance, Prioritizer |
| 5: Orchestration | 12 | LangGraph StateGraph |
| 5.5: TTT Layer 1 | 12.5 | Adaptive scoring via test-time training |
| 6: Dashboard | 13-16 | Streamlit + Plotly + Matplotlib export |
| 7: Integration | 17 | End-to-end tests |
| 8: TTT Layers 2-3 | 18-19 | Lens calibration + TTT-Mistral (future) |

**Total:** 19 tasks, full TDD coverage. TTT Layer 1 included in base build.

**Run the dashboard:** `streamlit run app/dashboard.py`

**Prerequisites:** vLLM serving Mistral 7B at `http://localhost:8000/v1`
