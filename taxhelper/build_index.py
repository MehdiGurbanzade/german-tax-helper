"""Downloads the laws, splits them into chunks and stores their embeddings in Qdrant.

Run once (and again after changing LAWS or EMBEDDING_MODEL):  python -m taxhelper.build_index
"""

import shutil

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from taxhelper.config import load_settings
from taxhelper.embeddings import get_embedder
from taxhelper.laws import download_law, parse_law, save_chunks

COLLECTION = "law_chunks"


def main() -> None:
    settings = load_settings()
    chunks = []
    for law_id in settings.law_ids:
        law_chunks = parse_law(download_law(law_id, settings.laws_dir))
        print(f"{law_id}: {len(law_chunks)} chunks")
        chunks.extend(law_chunks)
    save_chunks(chunks, settings.chunks_file)

    embedder = get_embedder(settings.embedding_model)
    vectors = embedder.embed_chunks(chunks)

    # Start from an empty folder: an interrupted earlier build or a model with another
    # vector size leaves files behind that Qdrant cannot load.
    shutil.rmtree(settings.qdrant_dir, ignore_errors=True)
    client = QdrantClient(path=str(settings.qdrant_dir))
    client.create_collection(COLLECTION, vectors_config=VectorParams(size=embedder.dimension, distance=Distance.COSINE))
    # The point id is the line number in chunks.jsonl, so retrieval can map hits back to chunks.
    client.upload_points(COLLECTION, [PointStruct(id=index, vector=vector) for index, vector in enumerate(vectors)])
    client.close()
    print(f"Index ready: {len(chunks)} chunks in {settings.qdrant_dir}")


if __name__ == "__main__":
    main()
