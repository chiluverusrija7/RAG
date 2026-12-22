"""Deterministic post-generation citation verification and abstention enforcement."""

from __future__ import annotations

from typing import Any

from src.config import ABSTENTION_MESSAGE


def _is_abstention_text(text: str) -> bool:
    low = text.strip().lower()
    markers = (
        "not available in the provided",
        "does not contain",
        "not covered in the provided",
        "not specified in the provided klh",
        "no information in the provided",
    )
    return any(m in low for m in markers) and len(low) < 260


def verify_and_enrich_response(
    raw_llm: dict[str, Any],
    retrieved_chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Ensure every citation maps strictly to a retrieved chunk; never invent sources."""
    chunk_map = {c["chunk_id"]: c for c in retrieved_chunks}

    abstained = bool(raw_llm.get("abstained", False))
    answer = str(raw_llm.get("answer", "")).strip()
    raw_citations = raw_llm.get("citations") or []
    history_correction = str(raw_llm.get("history_correction") or "").strip()
    conflicts_noted = str(raw_llm.get("conflicts_noted") or "").strip()

    if abstained or not answer or _is_abstention_text(answer):
        return {
            "abstained": True,
            "answer": ABSTENTION_MESSAGE,
            "citations": [],
            "dropped_citations": [],
            "history_correction": history_correction,
            "conflicts_noted": conflicts_noted,
        }

    verified: list[dict[str, Any]] = []
    dropped: list[str] = []
    seen_ids: set[str] = set()

    for cit in raw_citations:
        if not isinstance(cit, dict):
            continue
        cid = str(cit.get("chunk_id", "")).strip()
        if cid not in chunk_map:
            if cid:
                dropped.append(cid)
            continue
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        chunk = chunk_map[cid]
        verified.append(
            {
                "chunk_id": cid,
                "section": chunk["section"],
                "subsection": chunk.get("subsection", ""),
                "breadcrumb": chunk["breadcrumb"],
                "chunk_type": chunk["chunk_type"],
                "printed_pages": chunk["printed_pages"],
                "pdf_pages": chunk["pdf_pages"],
                "primary_pdf_page": chunk["pdf_pages"][0],
                "page_range_label": chunk["page_range_label"],
                "quote": str(cit.get("quote", "")).strip()[:280],
                "text": chunk["text"],
                "image_url": f"/api/pages/{chunk['pdf_pages'][0]}",
                "dense_score": chunk.get("dense_score"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
            }
        )

    # If the model answered without ANY valid retrieved citation, refuse safely rather than hallucinate.
    if not verified:
        return {
            "abstained": True,
            "answer": ABSTENTION_MESSAGE,
            "citations": [],
            "dropped_citations": dropped,
            "history_correction": history_correction,
            "conflicts_noted": conflicts_noted,
        }

    return {
        "abstained": False,
        "answer": answer,
        "citations": verified,
        "dropped_citations": dropped,
        "history_correction": history_correction,
        "conflicts_noted": conflicts_noted,
    }
