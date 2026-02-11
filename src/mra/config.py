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
