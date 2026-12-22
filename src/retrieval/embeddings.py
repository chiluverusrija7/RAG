"""Unified pretrained embedding provider for persistent ChromaDB.

Supports (in priority order, automatically matching whichever backend is installed):
1. sentence-transformers (BAAI/bge-small-en-v1.5)
2. fastembed ONNX (exact same BAAI/bge-small-en-v1.5 pretrained weights, ~10x lighter)
3. ChromaDB DefaultEmbeddingFunction (all-MiniLM-L6-v2 ONNX)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingProvider:
    """Encodes document chunks and queries into L2-normalized dense vectors."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.requested_model = model_name
        self.backend = ""
        self.active_model = model_name
        self.is_bge = "bge" in model_name.lower()
        self._model: Any = None
        self._init_backend()

    def _init_backend(self) -> None:
        # 1. Preferred: sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.requested_model)
            self.backend = "sentence-transformers"
            self.active_model = self.requested_model
            logger.info("Using sentence-transformers (%s)", self.active_model)
            return
        except Exception as exc:
            logger.info("sentence-transformers unavailable (%s); trying fastembed ONNX.", type(exc).__name__)

        # 2. Same BGE model via lightweight ONNX Runtime (fastembed)
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.requested_model)
            self.backend = "fastembed"
            self.active_model = self.requested_model
            logger.info("Using fastembed ONNX (%s)", self.active_model)
            return
        except Exception as exc:
            logger.info("fastembed unavailable (%s); trying chromadb ONNX default.", type(exc).__name__)

        # 3. ChromaDB built-in pretrained ONNX MiniLM-L6-v2
        try:
            from chromadb.utils import embedding_functions

            self._model = embedding_functions.DefaultEmbeddingFunction()
            self.backend = "chromadb-default-onnx"
            self.active_model = "all-MiniLM-L6-v2 (chromadb ONNX)"
            self.is_bge = False
            logger.info("Using ChromaDB default ONNX embedding function (%s)", self.active_model)
            return
        except Exception as exc:
            raise RuntimeError(
                f"No pretrained embedding backend available ({exc}). "
                "Install `sentence-transformers` or `fastembed` or `chromadb[onnx]`."
            ) from exc

    @staticmethod
    def _normalize(mat: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return mat / norms

    def encode_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        if self.backend == "sentence-transformers":
            arr = self._model.encode(
                texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
            )
            return np.asarray(arr, dtype=np.float32).tolist()
        if self.backend == "fastembed":
            vecs = list(self._model.embed(texts, batch_size=batch_size))
            arr = self._normalize(np.asarray(vecs, dtype=np.float32))
            return arr.tolist()
        vecs = self._model(texts)
        arr = self._normalize(np.asarray(vecs, dtype=np.float32))
        return arr.tolist()

    def encode_query(self, query: str) -> list[float]:
        q_text = (BGE_QUERY_PREFIX + query.strip()) if self.is_bge else query.strip()
        return self.encode_documents([q_text], batch_size=1)[0]
