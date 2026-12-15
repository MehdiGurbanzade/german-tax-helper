"""Hybrid search over the law chunks: embeddings for meaning, BM25 for exact legal terms."""

import re

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from taxhelper.build_index import COLLECTION
from taxhelper.config import Settings
from taxhelper.embeddings import embed_query, get_model, passage_text
from taxhelper.laws import LawChunk, load_chunks

# Reciprocal rank fusion (RRF). 60 is the usual value from the original paper (Cormack et al.,
# 2009); it stops the first places of one list from counting too much.
RRF_K = 60
# Each search method gives its 30 best texts; the fusion picks the final 6 from these.
CANDIDATES_PER_METHOD = 30
# Matches references like "§ 152 AO", "§§ 9a EStG" or "§ 19 Abs. 1 UStG" in a question.
REFERENCE = re.compile(r"§§?\s*(\d+[a-z]?)(?:\s+Abs(?:atz|\.)?\s*\d+[a-z]?)?\s+([A-Za-zÄÖÜäöü]+)")


class LawRetriever:
    def __init__(self, settings: Settings):
        self.chunks = load_chunks(settings.chunks_file)
        # Embedding one question is fast on the CPU, and it leaves the small GPU to the LLM.
        self.model = get_model(settings.embedding_model, settings.query_embedding_device)
        self.client = QdrantClient(path=str(settings.qdrant_dir))
        self.bm25 = BM25Okapi([tokenize(passage_text(chunk)) for chunk in self.chunks])

    def search(self, query: str, top_k: int) -> list[LawChunk]:
        """Adds up 1 / (60 + rank) from both rankings, so a chunk that is high in both wins.

        Using ranks instead of scores means the cosine similarity and the BM25 score never
        have to be put on the same scale.
        """
        fused: dict[int, float] = {}
        for ranking in (self._dense_ranking(query), self._bm25_ranking(query)):
            for rank, index in enumerate(ranking):
                fused[index] = fused.get(index, 0.0) + 1 / (RRF_K + rank + 1)
        # Paragraphs the user names explicitly always come first.
        for index in self._referenced_chunks(query):
            fused[index] = fused.get(index, 0.0) + 1.0
        best = sorted(fused, key=fused.get, reverse=True)[:top_k]
        return [self.chunks[index] for index in best]

    def close(self) -> None:
        self.client.close()

    def _dense_ranking(self, query: str) -> list[int]:
        vector = embed_query(self.model, query)
        points = self.client.query_points(COLLECTION, query=vector, limit=CANDIDATES_PER_METHOD).points
        return [point.id for point in points]

    def _bm25_ranking(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
        # Score 0 means not one word of the question is in the text.
        return [index for index in ranked[:CANDIDATES_PER_METHOD] if scores[index] > 0]

    def _referenced_chunks(self, query: str) -> list[int]:
        wanted = {(f"§ {number}", law.lower()) for number, law in REFERENCE.findall(query)}
        return [index for index, chunk in enumerate(self.chunks)
                if (chunk.section, chunk.law.lower()) in wanted]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())
