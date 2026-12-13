"""Turns a model name from .env into LiteLLM settings, for ADK agents and for plain LiteLLM calls.

A plain name ("qwen3:4b-instruct") is a model in the local Ollama. A name that starts with
"server/" ("server/qwen3-8-27b") runs on an OpenAI-compatible server, for example the course
server at FH Kiel. The app itself runs on Ollama; the server is for the judge in the evaluation.
"""

from google.adk.models.lite_llm import LiteLlm

from taxhelper.config import Settings

SERVER_PREFIX = "server/"
# Qwen3 on the server thinks before it answers unless the chat template is told not to.
# The thinking would eat the token limit and make every call several times slower.
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}
# The course server allows each group about 1000 tokens per minute and answers 429 with
# "retry-after: 60" when that is used up. The OpenAI client waits that long and tries again.
SERVER_RETRIES = 10


def is_server_model(model_name: str) -> bool:
    return model_name.startswith(SERVER_PREFIX)


def litellm_args(model_name: str, settings: Settings) -> dict:
    """The arguments litellm.completion needs to reach this model."""
    if is_server_model(model_name):
        if not settings.server_base_url or not settings.server_api_key:
            raise RuntimeError(f"{model_name} needs SERVER_BASE_URL and SERVER_API_KEY in .env.")
        return {"model": f"openai/{model_name.removeprefix(SERVER_PREFIX)}", "api_base": settings.server_base_url,
                "api_key": settings.server_api_key, "extra_body": NO_THINKING, "max_retries": SERVER_RETRIES}
    # Ollama cuts prompts longer than its context window without an error, and its default (4096)
    # is too small for six law texts plus the instructions, so the window is set explicitly.
    return {"model": f"ollama_chat/{model_name}", "api_base": settings.ollama_base_url,
            "num_ctx": settings.context_tokens}


def json_output(schema) -> dict:
    """response_format that makes the model server only allow JSON of this pydantic structure."""
    return {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}


def build_model(model_name: str, settings: Settings, max_tokens: int, json_schema=None) -> LiteLlm:
    extra = {"response_format": json_output(json_schema)} if json_schema is not None else {}
    return LiteLlm(**litellm_args(model_name, settings), max_tokens=max_tokens, **extra)
