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
        **kwargs,
    )
