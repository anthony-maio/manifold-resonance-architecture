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
    assert llm.logprobs is True
    assert llm.top_logprobs == 5
