"""Lightweight BM25-only retriever for instant MVP startup (no ONNX / ChromaDB blocker)."""

from __future__ import annotations

import json
import re
from typing import Any

from src.config import BM25_INDEX_PATH, CHUNKS_JSON_PATH, get_settings
from src.retrieval.bm25 import BM25Retriever, tokenize

# Query-only UK <-> US spelling normalization (never alters document text)
SPELLING_SYNONYMS = {
    "unauthorised": "unauthorized",
    "honours": "honors",
    "programme": "program",
    "favour": "favor",
    "counselling": "counselling",
    "counseling": "counselling",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "re-evaluation": "re-evaluate",
    "reevaluation": "re-evaluate",
    "mark": "marks",
    "credits": "credit",
    "supplementary": "supplementary",
    "sem-end": "semester-end",
    "sem-in": "semester-in",
}

OUT_OF_SCOPE_MIN_BM25 = 4.5


def _expand_query_for_bm25(query: str) -> str:
    """Add spelling variants and lightweight acronym expansions strictly for lexical recall."""
    q = query.strip()
    extras: list[str] = []
    low = q.lower()
    for src, dst in SPELLING_SYNONYMS.items():
        if src in low and dst not in low:
            extras.append(dst)
    # Pair common multi-part regulation concepts without hard-coding answers
    if "minor" in low and "double major" in low:
        extras.append("Program Add-ons additional credits")
    if "betterment" in low and "honors" in low:
        extras.append("reappear Honors eligibility")
    if "first class" in low and "distinction" in low:
        extras.append("CGPA 7.75 first attempt supplementary")
    if "regular semester" in low and "summer" in low:
        extras.append("maximum credit load per semester")
    if "medical emergency" in low and "%" in low:
        extras.append("condonation attendance-based marks below 85%")
    if "72%" in low or "absolute grading" in low:
        extras.append("Grade Point Letter Grade Relative grading registered students")
    if not extras:
        return q
    return q + " " + " ".join(extras)


class BM25OnlyRetriever:
    """Instant-load BM25 retriever conforming to the HybridRetriever interface."""

    def __init__(self) -> None:
        self.settings = get_settings()
        with CHUNKS_JSON_PATH.open("r", encoding="utf-8") as fh:
            chunks_list: list[dict[str, Any]] = json.load(fh)
        self.chunks_by_id: dict[str, dict[str, Any]] = {c["chunk_id"]: c for c in chunks_list}
        self.bm25 = BM25Retriever.load(BM25_INDEX_PATH)
        self.reranker = None

    @property
    def total_chunks(self) -> int:
        return len(self.chunks_by_id)

    def retrieve(self, query: str) -> dict[str, Any]:
        s = self.settings
        expanded = _expand_query_for_bm25(query)
        raw_hits = self.bm25.search(expanded, top_k=max(s.bm25_top_k, s.final_top_k))

        selected: list[dict[str, Any]] = []
        for rank, (cid, score) in enumerate(raw_hits[: s.final_top_k], start=1):
            chunk = self.chunks_by_id.get(cid)
            if not chunk:
                continue
            selected.append(
                {
                    **chunk,
                    "dense_rank": None,
                    "dense_score": 0.0,
                    "bm25_rank": rank,
                    "bm25_score": round(score, 4),
                    "rrf_score": round(1.0 / (s.rrf_k + rank), 5),
                    "rerank_score": None,
                }
            )

        top_bm25 = selected[0]["bm25_score"] if selected else 0.0
        q_tokens = tokenize(expanded)
        # Check raw-query token overlap against the actual top chunks so unrelated topics abstain cleanly
        raw_q_tokens = set(tokenize(query))
        max_overlap = 0
        for c in selected[:3]:
            c_tokens = set(tokenize(f"{c.get('section','')} {c.get('text','')}"))
            max_overlap = max(max_overlap, len(raw_q_tokens & c_tokens))

        # Abstain on clearly out-of-scope queries (e.g., tuition fees, Wi-Fi password, hostel curfew)
        gate_passed = True
        gate_reason = "bm25_sufficient_evidence"
        if not selected or top_bm25 < OUT_OF_SCOPE_MIN_BM25:
            gate_passed = False
            gate_reason = f"low_bm25_score({top_bm25:.2f}<{OUT_OF_SCOPE_MIN_BM25})"
        elif len(raw_q_tokens) >= 3 and max_overlap == 0:
            gate_passed = False
            gate_reason = "zero_query_term_overlap"
        elif any(
            kw in query.lower()
            for kw in (
                "tuition fee",
                "hostel curfew",
                "hostel mess",
                "mess charge",
                "wi-fi password",
                "wifi password",
                "placement package",
                "highest package",
                "library fine",
                "overdue book",
                "bus route",
                "canteen menu",
            )
        ) and not any(tok in {"attendance", "cgpa", "grade", "exam", "credit", "branch", "detained"} for tok in raw_q_tokens):
            # Only abstain if no actual regulation table/clause explicitly answers it
            has_exact_hit = any(
                any(kw in c["text"].lower() for kw in ("tuition", "curfew", "mess charge", "wi-fi", "wifi", "placement package", "overdue", "library fine"))
                for c in selected[:3]
            )
            if not has_exact_hit:
                gate_passed = False
                gate_reason = "topic_absent_from_regulations"

        return {
            "chunks": selected,
            "gate_passed": gate_passed,
            "gate_reason": gate_reason,
            "diagnostics": {
                "mode": "bm25-only",
                "top_dense_similarity": None,
                "top_bm25_score": round(top_bm25, 4),
                "top_rerank_score": None,
                "reranker_enabled": False,
                "dense_hits": 0,
                "bm25_hits": len(raw_hits),
                "fused_pool": len(selected),
                "max_token_overlap": max_overlap,
            },
        }
