"""Turns law texts and questions into vectors with a sentence-transformers model."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from taxhelper.laws import LawChunk


def passage_text(chunk: LawChunk) -> str:
    """The title often holds the word people search for (e.g. "Verspätungszuschlag")."""
    return f"{chunk.citation} {chunk.title}\n{chunk.text}"


@lru_cache(maxsize=2)
def get_model(model_name: str, device: str | None = None) -> SentenceTransformer:
    """Loaded once per process; device None picks the GPU if there is one."""
    return SentenceTransformer(model_name, device=device)


def embed_chunks(model: SentenceTransformer, chunks: list[LawChunk]) -> list[list[float]]:
    texts = [passage_text(chunk) for chunk in chunks]
    # Normalized: every vector has the same length, so only its direction (the meaning) counts.
    return model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True).tolist()


def embed_query(model: SentenceTransformer, query: str) -> list[float]:
    return model.encode(query, normalize_embeddings=True).tolist()
