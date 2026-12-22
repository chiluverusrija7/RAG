"""Hybrid retrieval combining dense ChromaDB search, BM25, weighted RRF, and optional reranking."""

from __future__ import annotations

import json
import logging
from typing import Any

from src.config import BM25_INDEX_PATH, CHUNKS_JSON_PATH, get_settings
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.vector import VectorRetriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Weighted Reciprocal Rank Fusion + optional CrossEncoder reranker + abstention gate."""

    def __init__(self) -> None:
        self.settings = get_settings()
        with CHUNKS_JSON_PATH.open("r", encoding="utf-8") as fh:
            chunks_list: list[dict[str, Any]] = json.load(fh)
        self.chunks_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in chunks_list}

        self.bm25 = BM25Retriever.load(BM25_INDEX_PATH)
        self.vector = VectorRetriever(self.settings.embedding_model)
        self.reranker = None
        if self.settings.enable_reranker:
            try:
                from sentence_transformers import CrossEncoder

                self.reranker = CrossEncoder(self.settings.reranker_model)
                logger.info("Loaded reranker: %s", self.settings.reranker_model)
            except Exception as exc:
                logger.warning("Reranker unavailable (%s); continuing with RRF only.", exc)
                self.reranker = None

    @property
    def total_chunks(self) -> int:
        return len(self.chunks_by_id)

    def retrieve(self, query: str) -> dict[str, Any]:
        """Run hybrid retrieval and return candidates plus abstention-gate diagnostics."""
        s = self.settings
        dense_hits = self.vector.search(query, top_k=s.dense_top_k)
        bm25_hits = self.bm25.search(query, top_k=s.bm25_top_k)

        dense_scores = {cid: score for cid, score in dense_hits}
        dense_ranks = {cid: r for r, (cid, _) in enumerate(dense_hits, start=1)}
        bm25_scores = {cid: score for cid, score in bm25_hits}
        bm25_ranks = {cid: r for r, (cid, _) in enumerate(bm25_hits, start=1)}

        all_cids = list(dict.fromkeys([c for c, _ in dense_hits] + [c for c, _ in bm25_hits]))
        fused: list[dict[str, Any]] = []
        for cid in all_cids:
            if cid not in self.chunks_by_id:
                continue
            d_rank = dense_ranks.get(cid)
            b_rank = bm25_ranks.get(cid)
            rrf_score = 0.0
            if d_rank is not None:
                rrf_score += s.dense_weight / (s.rrf_k + d_rank)
            if b_rank is not None:
                rrf_score += s.bm25_weight / (s.rrf_k + b_rank)

            chunk = self.chunks_by_id[cid]
            fused.append(
                {
                    **chunk,
                    "dense_rank": d_rank,
                    "dense_score": round(dense_scores.get(cid, 0.0), 4),
                    "bm25_rank": b_rank,
                    "bm25_score": round(bm25_scores.get(cid, 0.0), 4),
                    "rrf_score": round(rrf_score, 5),
                    "rerank_score": None,
                }
            )

        fused.sort(key=lambda item: item["rrf_score"], reverse=True)
        pool = fused[: max(s.final_top_k * 2, 14)]

        if self.reranker is not None and pool:
            pairs = [
                (query, f"{c['breadcrumb']} ({c['page_range_label']})\n{c['text'][:1600]}")
                for c in pool
            ]
            try:
                scores = self.reranker.predict(pairs)
                for item, sc in zip(pool, scores):
                    item["rerank_score"] = round(float(sc), 4)
                pool.sort(key=lambda item: (item["rerank_score"], item["rrf_score"]), reverse=True)
            except Exception as exc:
                logger.warning("Reranker predict failed (%s); falling back to RRF order.", exc)

        selected = pool[: s.final_top_k]

        top_dense = max((c["dense_score"] for c in dense_hits_to_dicts(dense_hits)), default=0.0)
        top_bm25 = max((sc for _, sc in bm25_hits), default=0.0)
        top_rerank = (
            max((c["rerank_score"] for c in selected if c["rerank_score"] is not None), default=None)
        )

        # Conservative low-evidence abstention gate (tuned to prevent false refusals on valid queries)
        gate_passed = True
        gate_reason = "sufficient_evidence"
        if not selected:
            gate_passed = False
            gate_reason = "no_candidates"
        elif top_rerank is not None and top_rerank < s.min_rerank_score and top_dense < 0.66:
            gate_passed = False
            gate_reason = f"low_rerank({top_rerank:.2f}<{s.min_rerank_score})"
        elif top_bm25 == 0.0 and top_dense < s.min_combined_bm25_zero_dense:
            gate_passed = False
            gate_reason = f"zero_bm25_and_low_dense({top_dense:.3f})"
        elif top_dense < s.min_dense_similarity and (top_rerank is None or top_rerank < 0.0):
            gate_passed = False
            gate_reason = f"low_dense_similarity({top_dense:.3f}<{s.min_dense_similarity})"

        return {
            "chunks": selected,
            "gate_passed": gate_passed,
            "gate_reason": gate_reason,
            "diagnostics": {
                "top_dense_similarity": round(top_dense, 4),
                "top_bm25_score": round(top_bm25, 4),
                "top_rerank_score": top_rerank,
                "reranker_enabled": self.reranker is not None,
                "dense_hits": len(dense_hits),
                "bm25_hits": len(bm25_hits),
                "fused_pool": len(pool),
            },
        }


def dense_hits_to_dicts(dense_hits: list[tuple[str, float]]) -> list[dict[str, float]]:
    return [{"dense_score": sc} for _, sc in dense_hits]
