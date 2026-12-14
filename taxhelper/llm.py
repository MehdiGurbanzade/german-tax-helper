"""Sends messages to the LLM and returns its reply.

The course server runs a 27B model that answers faster and better than our 4B model on a
laptop GPU. It needs the internet and has a rate limit per minute, so the local Ollama model
answers whenever the server can't.
"""

import requests

from taxhelper.config import Settings

# Legal answers should be stable, not creative.
TEMPERATURE = 0.2
# A long answer on a small GPU takes about a minute; this only stops a request that hangs.
OLLAMA_TIMEOUT_SECONDS = 300
# The server answers in a few seconds. If it takes longer, the local model is the faster way.
SERVER_TIMEOUT_SECONDS = 30


def chat(settings: Settings, system: str, user: str, max_tokens: int, json_schema: dict | None = None,
         use_server: bool = True) -> str:
    """One system and one user message in, the reply text out.

    With json_schema, the reply is JSON of exactly that shape (structured output).
    use_server=False sends the request to the local model even when a server is set.
    """
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if use_server and settings.uses_server:
        try:
            return _server_chat(settings, messages, max_tokens, json_schema)
        except requests.RequestException:
            # No internet, rate limit reached or server down: the user still gets an answer.
            pass
    return _ollama_chat(settings, messages, max_tokens, json_schema)


def _server_chat(settings: Settings, messages: list[dict], max_tokens: int, json_schema: dict | None) -> str:
    body = {
        "model": settings.server_model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
        # Qwen3 thinks before it answers by default. That spends the whole token budget on
        # thinking, makes answers about five times slower and is not needed with the law texts given.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if json_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": json_schema}}
    response = requests.post(f"{settings.server_base_url}/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {settings.server_api_key}"},
                             timeout=SERVER_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _ollama_chat(settings: Settings, messages: list[dict], max_tokens: int, json_schema: dict | None) -> str:
    body = {
        "model": settings.llm_model,
        "messages": messages,
        "stream": False,
        # Same reason as on the server: a thinking model (e.g. qwen3.5) would spend the token
        # budget on thinking and return an empty answer. Models without thinking ignore this.
        "think": False,
        # Ollama cuts longer prompts without an error, and its default context is too small
        # for six law texts plus the instructions, so we set it explicitly.
        "options": {"temperature": TEMPERATURE, "num_ctx": settings.context_tokens, "num_predict": max_tokens},
    }
    if json_schema:
        body["format"] = json_schema
    url = f"{settings.ollama_base_url}/api/chat"
    response = requests.post(url, json=body, timeout=OLLAMA_TIMEOUT_SECONDS)
    # On a 4 GB GPU, loading the model sometimes crashes inside Ollama's CUDA code and Ollama
    # answers 500. The second load works, so one retry hides this from the user.
    if response.status_code == 500:
        response = requests.post(url, json=body, timeout=OLLAMA_TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["message"]["content"]
