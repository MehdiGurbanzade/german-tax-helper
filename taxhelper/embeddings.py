"""Thin wrapper around sentence-transformers that knows about the e5 prefixes."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from taxhelper.laws import LawChunk


class Embedder:
    def __init__(self, model_name: str, device: str | None = None):
        self.model = SentenceTransformer(model_name, device=device)
        # e5 models were trained with "query: " and "passage: " in front of the text
        # and give clearly worse results without them.
        self.uses_e5_prefixes = "e5" in model_name.lower()

    @property
    def dimension(self) -> int:
        return self.model.get_embedding_dimension()

    def embed_chunks(self, chunks: list[LawChunk]) -> list[list[float]]:
        texts = [self._prefix("passage", passage_text(chunk)) for chunk in chunks]
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=True).tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.model.encode(self._prefix("query", query), normalize_embeddings=True).tolist()

    def _prefix(self, kind: str, text: str) -> str:
        return f"{kind}: {text}" if self.uses_e5_prefixes else text


def passage_text(chunk: LawChunk) -> str:
    """The title often holds the keyword people search for (e.g. "Verspätungszuschlag")."""
    return f"{chunk.citation} {chunk.title}\n{chunk.text}"


@lru_cache(maxsize=2)
def get_embedder(model_name: str, device: str | None = None) -> Embedder:
    """device None picks the GPU if there is one."""
    return Embedder(model_name, device)
