import streamlit as st
import asyncio
from pathlib import Path
from openai import APIConnectionError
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
    jsd_llm = create_llm(config, temperature=0.0, logprobs=True, top_logprobs=20)

    compiled = build_graph(
        nli=nli,
        embedder=embedder,
        kg=kg,
        llm_factory=llm_factory,
        inquiry_llm=inquiry_llm,
        jsd_llm=jsd_llm,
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

    try:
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
    except (APIConnectionError, ConnectionError) as e:
        st.session_state.running = False
        st.error(
            f"Cannot connect to vLLM at **{config.vllm_base_url}**\n\n"
            "Start vLLM first:\n"
            "```bash\n"
            "vllm serve mistralai/Mistral-7B-Instruct-v0.3 --port 8000\n"
            "```\n\n"
            "Or set `MRA_VLLM_BASE_URL` in `.env` to point at a remote server."
        )

if pause_button:
    st.session_state.running = False
