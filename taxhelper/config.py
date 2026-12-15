"""All settings come from the .env file, so no model name or path is hardcoded."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    llm_model: str
    embedding_model: str
    law_ids: tuple[str, ...]
    data_dir: Path
    # How many law texts the model gets for one question.
    top_k: int
    # Context size for Ollama. If it is too small, Ollama silently drops part of the prompt.
    context_tokens: int
    # "cpu" keeps the small GPU free for the LLM; None means: use the GPU if there is one.
    query_embedding_device: str | None
    # Optional OpenAI-compatible server (the course server). Without all three, only Ollama is used.
    server_base_url: str | None
    server_model: str | None
    server_api_key: str | None

    @property
    def uses_server(self) -> bool:
        return bool(self.server_base_url and self.server_model and self.server_api_key)

    @property
    def laws_dir(self) -> Path:
        return self.data_dir / "laws"

    @property
    def chunks_file(self) -> Path:
        return self.data_dir / "chunks.jsonl"

    @property
    def qdrant_dir(self) -> Path:
        return self.data_dir / "qdrant"


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=_required("LLM_MODEL"),
        embedding_model=_required("EMBEDDING_MODEL"),
        law_ids=tuple(law.strip() for law in _required("LAWS").split(",") if law.strip()),
        data_dir=Path(os.getenv("DATA_DIR", "data")),
        top_k=int(os.getenv("TOP_K", "6")),
        context_tokens=int(os.getenv("LLM_CONTEXT_TOKENS", "8192")),
        query_embedding_device=os.getenv("QUERY_EMBEDDING_DEVICE") or None,
        server_base_url=os.getenv("SERVER_BASE_URL") or None,
        server_model=os.getenv("SERVER_MODEL") or None,
        server_api_key=os.getenv("SERVER_API_KEY") or None,
    )


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value
