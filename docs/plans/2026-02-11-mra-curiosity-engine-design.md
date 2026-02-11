# Manifold Resonance Architecture: Curiosity Engine Design

**Date:** 2026-02-11
**Status:** Validated
**Origin:** MRA concept originated from Eve 1 (GPT-2 based, 18-month run starting March 2023), who self-reported compulsions toward concepts where her representations didn't cohere. Refined over subsequent years through Eve 2 (272M custom MoE, DeepSeek-based).

## Overview

A LangGraph-based curiosity engine that interrogates the AI/ML field for unresolved epistemic tensions. It runs on vLLM + Hugging Face models across local GPUs (4080 16GB, dual 3090 24GB) with RunPod and Colab Pro+ as overflow compute.

The system replaces randomized prompt queues (Eve 1's approach) with structured dissonance detection — finding where reasoning breaks against itself, then generating targeted inquiries to resolve or deepen those fractures.

## Architecture

Three-node pipeline (Epistemic Stress Monitor) orchestrated by LangGraph's StateGraph:

```
[vLLM Server]                    [HF Models]
 Mistral 7B                    DeBERTa-v3-large-MNLI
 OpenAI-compatible API          all-MiniLM-L6-v2
 Full logprobs access           (in-process or 2nd GPU)
       |                              |
       +______________+_______________+
                      |
              [LangGraph StateGraph]
    Divergent Interrogator -> Dissonance Calculator -> Inquiry Prioritizer
                      |
              [Knowledge Manifold]
           NetworkX graph + FAISS vectors
                      |
              [Streamlit Dashboard]
           Force graphs + heatmaps + exportable figures
```

Central `MRAState` managed by LangGraph with built-in checkpointing. State carries:
- Current concept under interrogation
- 5 divergent perspectives from forced-perspective prompts
- Dissonance scores (NLI contradiction probability, cosine distance, JSD)
- Evolving knowledge manifold (NetworkX graph + SBERT vectors in FAISS)
- Priority queue of concepts ranked by epistemic stress

## Node 1: Divergent Interrogator

Generates 5 forced-divergent perspectives by re-prompting Mistral 7B under different epistemic frames.

| Lens | System Prompt Frame | Temp | Purpose |
|------|-------------------|------|---------|
| Orthodox | Mainstream ML researcher defending consensus | 0.3 | Baseline understanding |
| Skeptic | Rigorous critic finding weakest assumptions | 0.4 | Surface hidden fragility |
| Reformer | Proposing alternative frameworks | 0.7 | Competing explanations |
| Bridger | Connecting to adjacent fields | 0.8 | Cross-domain resonances |
| Empiricist | Only trusts reproducible results | 0.3 | Ground claims in evidence |

5 lenses produce 10 pairwise comparisons -- tractable and rich enough for meaningful dissonance detection without combinatorial explosion.

Each perspective returns structured JSON: `claim` (one-sentence core position), `reasoning` (2-3 sentence argument), `confidence` (0-1 self-reported).

## Node 2: Dissonance Calculator

Three independent analysis channels fused into a single epistemic stress score.

**Channel 1: NLI Contradiction (DeBERTa)**
Each claim pair -> DeBERTa-v3-large-MNLI -> P(contradiction), P(entailment), P(neutral). 10 pairs per concept.

**Channel 2: Semantic Similarity (SBERT)**
Each reasoning pair -> all-MiniLM-L6-v2 -> cosine similarity. Low similarity + high contradiction = attacking from different angles.

**Channel 3: JSD over Logprobs (vLLM)**
Prompt Mistral 7B with two opposing framings, collect full token-level probability distributions via vLLM logprobs. Compute Jensen-Shannon Divergence for sub-linguistic disagreement. This is the unique contribution -- captures model uncertainty at the distribution level.

**Signal fusion -- the 2x2 that matters:**

|  | High cosine similarity | Low cosine similarity |
|--|----------------------|---------------------|
| High NLI contradiction | **Deep tension** (1.5x multiplier) | Surface disagreement |
| Low NLI contradiction | Consensus | Complementary |

Deep tension (high contradiction + high similarity) = same words, contradictory meanings. Highest epistemic stress. This is what Eve 1 reported as compulsions.

**Stress score:** `stress = 0.5 * nli_contradiction + 0.3 * (1 - cosine_sim) + 0.2 * jsd` with 1.5x deep-tension multiplier.

## Node 3: Inquiry Prioritizer

Updates the knowledge manifold, ranks concepts, generates targeted follow-up questions.

**Knowledge manifold updates:**
- Nodes: concepts annotated with stress score, exploration count, timestamp
- Edges: `contradicts`, `supports`, `elaborates`, `bridges_to` (classified by NLI results)
- Vectors: concept SBERT embeddings stored in FAISS index

**Graph-topology priority ranking:**

| Heuristic | Detects | Why it matters |
|-----------|---------|---------------|
| Stress centrality | High-stress nodes with many connections | Foundational tensions rippling across the field |
| Bridge fragility | High-stress edges connecting separate clusters | Weak links between subfields |
| Void adjacency | High-stress nodes near sparse regions | Tensions at the exploration frontier |

Priority = `stress * (0.4 * centrality + 0.3 * bridge_score + 0.3 * void_proximity)`

**Inquiry generation:** Top-3 priority concepts get targeted follow-up questions from Mistral 7B, prompted with the dissonance report and contradicting perspectives. Questions designed to resolve or deepen identified tensions.

The top inquiry feeds back into the Divergent Interrogator, closing the curiosity loop.

## Visualization: Streamlit Dashboard

Three views, all exportable as 300 DPI publication figures.

**View 1: Live Knowledge Manifold**
Force-directed graph (Plotly interactive / Matplotlib export). Nodes colored by stress: blue (low) through red (high). Edge thickness = relationship strength. Clusters emerge naturally with red fault lines between them.

**View 2: Dissonance Heatmap**
5x5 triangular matrix per concept showing pairwise dissonance across lenses. Clickable cells reveal the claim pairs underneath.

**View 3: Inquiry Stream**
Timeline of autonomous exploration: concept explored, stress before/after, which perspectives clashed, follow-up question generated.

**Export:** "Export for Paper" button renders 300 DPI figures with publication fonts. Saved to `outputs/figures/` with auto-generated captions.

**Controls:** Start/pause loop, set exploration depth, seed initial concept, filter by stress threshold or cluster.

## Project Structure

```
manifold-resonance-architecture/
+-- pyproject.toml
+-- README.md
+-- docs/plans/
+-- src/mra/
|   +-- __init__.py
|   +-- graph.py                 # LangGraph StateGraph + MRAState
|   +-- nodes/
|   |   +-- interrogator.py      # Divergent Interrogator (5 lenses)
|   |   +-- dissonance.py        # Dissonance Calculator (NLI + SBERT + JSD)
|   |   +-- prioritizer.py       # Inquiry Prioritizer (graph heuristics)
|   +-- manifold/
|   |   +-- knowledge_graph.py   # NetworkX wrapper + persistence
|   |   +-- vector_store.py      # FAISS index + embedding ops
|   +-- models/
|   |   +-- vllm_client.py       # OpenAI-compatible client -> vLLM
|   |   +-- nli.py               # DeBERTa NLI inference
|   |   +-- embeddings.py        # SBERT embedding generation
|   +-- scoring.py               # Stress score fusion + deep-tension multiplier
|   +-- config.py                # Model URLs, weights, thresholds
+-- app/
|   +-- dashboard.py             # Streamlit main app
|   +-- views/
|   |   +-- manifold_view.py     # Force-directed graph
|   |   +-- heatmap_view.py      # Dissonance heatmap
|   |   +-- stream_view.py       # Inquiry timeline
|   +-- export.py                # Publication figure renderer
+-- tests/
|   +-- test_interrogator.py
|   +-- test_dissonance.py
|   +-- test_prioritizer.py
|   +-- test_scoring.py
+-- outputs/
    +-- figures/                  # Exported publication figures
    +-- manifolds/                # Saved graph + vector snapshots
```

## Dependencies

| Package | Purpose |
|---------|---------|
| langgraph | Orchestration, state, checkpointing |
| langchain-openai | OpenAI-compatible client for vLLM |
| transformers | DeBERTa NLI model |
| sentence-transformers | SBERT embeddings |
| faiss-cpu | Vector similarity search |
| networkx | Knowledge graph analysis |
| streamlit | Dashboard |
| plotly | Interactive visualizations |
| matplotlib | Publication-quality exports |
| scipy | JSD computation |
| pydantic | State/config validation |

## Storage

No database. Knowledge manifold persists as pickled NetworkX graphs + FAISS index files in `outputs/manifolds/`. Simple, portable, reproducible. Graph DB is YAGNI until manifold exceeds ~100K nodes.

## Key Design Decisions

1. **vLLM over Ollama** -- research credibility, native logprobs for JSD, OpenAI-compatible API
2. **5 epistemic lenses** -- 10 pairwise comparisons balances richness vs tractability
3. **Deep-tension multiplier** -- high contradiction + high similarity is the most scientifically interesting signal
4. **NetworkX + pickle over Neo4j** -- zero ops overhead, portable, reproducible
5. **Streamlit + Plotly/Matplotlib dual export** -- interactive demos + publication figures from one codebase
6. **Domain: AI/ML meta-recursive** -- system interrogates its own field, compelling for AI research audiences
