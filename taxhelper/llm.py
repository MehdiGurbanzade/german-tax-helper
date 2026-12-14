"""Sends messages to the local Ollama server and returns the model's reply."""

import requests

from taxhelper.config import Settings

# Legal answers should be stable, not creative.
TEMPERATURE = 0.2
# A long answer on a small GPU takes about a minute; this only stops a request that hangs.
TIMEOUT_SECONDS = 300


def chat(settings: Settings, system: str, user: str, max_tokens: int, json_schema: dict | None = None) -> str:
    """One system and one user message in, the reply text out.

    With json_schema, Ollama only returns JSON of exactly that shape (structured output).
    """
    body = {
        "model": settings.llm_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        # Ollama cuts longer prompts without an error, and its default context is too small
        # for six law texts plus the instructions, so we set it explicitly.
        "options": {"temperature": TEMPERATURE, "num_ctx": settings.context_tokens, "num_predict": max_tokens},
    }
    if json_schema:
        body["format"] = json_schema
    url = f"{settings.ollama_base_url}/api/chat"
    response = requests.post(url, json=body, timeout=TIMEOUT_SECONDS)
    # On a 4 GB GPU, loading the model sometimes crashes inside Ollama's CUDA code and Ollama
    # answers 500. The second load works, so one retry hides this from the user.
    if response.status_code == 500:
        response = requests.post(url, json=body, timeout=TIMEOUT_SECONDS)
    response.raise_for_status()
    return response.json()["message"]["content"]
