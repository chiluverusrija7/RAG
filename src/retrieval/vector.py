"""Dense vector retrieval using Sentence Transformers and persistent ChromaDB."""

from __future__ import annotations

from typing import Any

import chromadb

from src.config import CHROMA_COLLECTION_NAME, CHROMA_DIR, get_settings
from src.retrieval.embeddings import EmbeddingProvider


class VectorRetriever:
    """Persistent ChromaDB + pretrained dense cosine similarity retriever."""

    def __init__(self, embedding_model: str | None = None) -> None:
        settings = get_settings()
        self.model_name = embedding_model or settings.embedding_model
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(name=CHROMA_COLLECTION_NAME)
        # Ensure query embedder matches the exact backend/model used at index time
        col_meta = self.collection.metadata or {}
        indexed_model = col_meta.get("embedding_model") or self.model_name
        self.embedder = EmbeddingProvider(indexed_model)
        self.model_name = self.embedder.active_model

    def count(self) -> int:
        return self.collection.count()

    def search(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        """Return (chunk_id, cosine_similarity) pairs sorted descending."""
        if not query.strip():
            return []
        q_vec = self.embedder.encode_query(query.strip())
        res: dict[str, Any] = self.collection.query(
            query_embeddings=[q_vec],
            n_results=min(top_k, max(1, self.collection.count())),
            include=["distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        results: list[tuple[str, float]] = []
        for cid, dist in zip(ids, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append((cid, sim))
        return results
