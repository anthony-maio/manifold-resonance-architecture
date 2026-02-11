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
