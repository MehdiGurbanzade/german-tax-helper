"""Hybrid search over the law chunks: embeddings for meaning, BM25 for exact legal terms."""

import re
from dataclasses import dataclass

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from taxhelper.build_index import COLLECTION
from taxhelper.config import Settings
from taxhelper.embeddings import get_embedder, passage_text
from taxhelper.laws import LawChunk, load_chunks

# Reciprocal rank fusion constant from Cormack et al. (2009); 60 is the usual default.
RRF_K = 60
CANDIDATES_PER_METHOD = 30
USER_TEXT_WEIGHT = 2.0
# Matches references like "§ 152 AO", "§§ 9a EStG" or "§ 19 Abs. 1 UStG" in a question or letter.
REFERENCE = re.compile(r"§§?\s*(\d+[a-z]?)(?:\s+Abs(?:atz|\.)?\s*\d+[a-z]?)?\s+([A-Za-zÄÖÜäöü]+)")


@dataclass(frozen=True)
class SearchHit:
    chunk: LawChunk
    score: float


class LawRetriever:
    def __init__(self, settings: Settings):
        self.chunks = load_chunks(settings.chunks_file)
        # Embedding one query is fast on the CPU, and it leaves the small GPU to the LLM.
        self.embedder = get_embedder(settings.embedding_model, settings.query_embedding_device)
        self.client = QdrantClient(path=str(settings.qdrant_dir))
        self.bm25 = BM25Okapi([tokenize(passage_text(chunk)) for chunk in self.chunks])

    def search(self, query: str, top_k: int, extra_queries: list[str] = ()) -> list[SearchHit]:
        """Fuses dense and BM25 rankings of the user's text and of the LLM's search queries.

        The user's own text counts double: on our test set the LLM queries alone were sometimes
        off topic, and keeping only the best score per query let one bad query push out the
        right paragraph (11 of 21 hits, against 14 of 21 with this fusion).
        """
        weighted = [(query, USER_TEXT_WEIGHT)] + [(extra, 1.0) for extra in extra_queries]
        fused: dict[int, float] = {}
        for text, weight in weighted:
            for ranking in (self._dense_ranking(text), self._bm25_ranking(text)):
                for rank, index in enumerate(ranking):
                    fused[index] = fused.get(index, 0.0) + weight / (RRF_K + rank + 1)
        # Paragraphs the user names explicitly always come first.
        for index in self._referenced_chunks(query):
            fused[index] = fused.get(index, 0.0) + 1.0
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [SearchHit(self.chunks[index], fused[index]) for index in best]

    def close(self) -> None:
        self.client.close()

    def _dense_ranking(self, query: str) -> list[int]:
        vector = self.embedder.embed_query(query)
        points = self.client.query_points(COLLECTION, query=vector, limit=CANDIDATES_PER_METHOD).points
        return [point.id for point in points]

    def _bm25_ranking(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        return [index for index in ranked[:CANDIDATES_PER_METHOD] if scores[index] > 0]

    def _referenced_chunks(self, query: str) -> list[int]:
        wanted = {(f"§ {number}", law.lower()) for number, law in REFERENCE.findall(query)}
        return [index for index, chunk in enumerate(self.chunks)
                if (chunk.section, chunk.law.lower()) in wanted]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
