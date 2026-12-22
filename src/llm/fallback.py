"""Transparent BM25 extractive fallback when Groq API is not configured or unavailable.

Never fabricates answers, never hard-codes answers, and NEVER claims to be Groq-generated.
Returns verbatim passages retrieved directly from KLH_Document.pdf with exact page citations.
"""

from __future__ import annotations

from typing import Any

from src.config import ABSTENTION_MESSAGE


def build_extractive_fallback(
    question: str,
    chunks: list[dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    """Format top BM25-retrieved KLH passages cleanly with exact source citations."""
    top = chunks[:4]
    if not top:
        return {
            "abstained": True,
            "answer": ABSTENTION_MESSAGE,
            "citations": [],
            "notice": f"Groq unavailable ({reason}). No matching passages found in KLH_Document.pdf.",
        }

    lines = [
        "**Retrieved Directly from KLH_Document.pdf (BM25 Extractive Fallback — Not Groq-Generated):**",
        "",
    ]
    citations: list[dict[str, Any]] = []
    for idx, chunk in enumerate(top, start=1):
        excerpt = chunk["text"].strip()
        max_len = 1400 if chunk.get("has_table") or chunk.get("chunk_type") == "table" else 850
        if len(excerpt) > max_len:
            excerpt = excerpt[:max_len].rsplit(" ", 1)[0] + "…"
        lines.append(f"### {idx}. {chunk['breadcrumb']} — *{chunk['page_range_label']}*")
        lines.append(excerpt)
        lines.append("")

        first_line = chunk["text"].strip().split("\n")[0][:200]
        citations.append(
            {
                "chunk_id": chunk["chunk_id"],
                "section": chunk["section"],
                "subsection": chunk.get("subsection", ""),
                "breadcrumb": chunk["breadcrumb"],
                "chunk_type": chunk["chunk_type"],
                "printed_pages": chunk["printed_pages"],
                "pdf_pages": chunk["pdf_pages"],
                "primary_pdf_page": chunk["pdf_pages"][0],
                "page_range_label": chunk["page_range_label"],
                "quote": first_line,
                "text": chunk["text"],
                "image_url": f"/api/pages/{chunk['pdf_pages'][0]}",
                "dense_score": chunk.get("dense_score"),
                "bm25_score": chunk.get("bm25_score"),
                "rrf_score": chunk.get("rrf_score"),
                "rerank_score": chunk.get("rerank_score"),
            }
        )

    return {
        "abstained": False,
        "answer": "\n".join(lines).strip(),
        "citations": citations,
        "notice": (
            f"Showing live BM25-retrieved verbatim PDF passages because {reason}. "
            "Paste your GROQ_API_KEY in E:\\RAG\\.env to enable synthesized Groq LLM answers."
        ),
    }
