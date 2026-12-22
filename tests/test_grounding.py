"""Unit tests for deterministic citation verification and abstention safety."""

from __future__ import annotations

from src.config import ABSTENTION_MESSAGE
from src.llm.verifier import verify_and_enrich_response

SAMPLE_CHUNKS = [
    {
        "chunk_id": "klh_p11_c020",
        "section": "Attendance requirements leading to promotion",
        "subsection": "",
        "breadcrumb": "Attendance requirements leading to promotion",
        "chunk_type": "prose",
        "printed_pages": [12],
        "pdf_pages": [11],
        "page_range_label": "Printed p. 12 (PDF p. 11)",
        "text": "Minimum Attendance: 85% attendance is required for course promotion and appearing for the semester-end exam.",
        "dense_score": 0.81,
        "bm25_score": 9.4,
        "rrf_score": 0.016,
        "rerank_score": 6.2,
    }
]


def test_drops_fabricated_citation_ids():
    raw = {
        "abstained": False,
        "answer": "Minimum attendance is 85%.",
        "citations": [
            {"chunk_id": "klh_p11_c020", "quote": "85% attendance is required"},
            {"chunk_id": "fake_chunk_999", "quote": "invented rule"},
        ],
        "history_correction": "",
        "conflicts_noted": "",
    }
    out = verify_and_enrich_response(raw, SAMPLE_CHUNKS)
    assert out["abstained"] is False
    assert [c["chunk_id"] for c in out["citations"]] == ["klh_p11_c020"]
    assert out["dropped_citations"] == ["fake_chunk_999"]


def test_forces_abstention_when_no_valid_citations_remain():
    raw = {
        "abstained": False,
        "answer": "Tuition fee is Rs. 2,00,000.",
        "citations": [{"chunk_id": "nonexistent", "quote": "made up"}],
        "history_correction": "",
        "conflicts_noted": "",
    }
    out = verify_and_enrich_response(raw, SAMPLE_CHUNKS)
    assert out["abstained"] is True
    assert out["answer"] == ABSTENTION_MESSAGE
    assert out["citations"] == []


def test_preserves_explicit_abstention():
    raw = {
        "abstained": True,
        "answer": "Not found.",
        "citations": [],
        "history_correction": "",
        "conflicts_noted": "",
    }
    out = verify_and_enrich_response(raw, SAMPLE_CHUNKS)
    assert out["abstained"] is True
    assert out["answer"] == ABSTENTION_MESSAGE
