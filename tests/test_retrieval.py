"""Retrieval recall tests running through the real HybridRetriever (no hard-coded answers)."""

from __future__ import annotations

import pytest

from src.retrieval.hybrid import HybridRetriever

# Expected PDF page hit(s) for each official handout query (used strictly to score retrieval recall).
HANDOUT_RETRIEVAL_CASES = [
    ("What is the minimum attendance needed for course promotion and to write the semester-end exam?", {11, 27}),
    ("I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?", {11}),
    ("In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?", {12, 13}),
    ("Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?", {15}),
    ("What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?", {10, 17}),
    ("Who is eligible for a betterment exam, and how does it affect an Honors degree?", {16}),
    ("What is the maximum number of credits I can register for in a regular semester and in the summer term?", {5, 6}),
    ("What is the difference between a Minor degree and a Double Major in additional credits required?", {4}),
    ("What are the penalties for copying from unauthorised material and for impersonation in an examination?", {20, 21}),
    ("Can I change my branch? Who is eligible, and from which semester does the change take effect?", {9, 10}),
]


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    return HybridRetriever()


@pytest.mark.parametrize("query,expected_pdf_pages", HANDOUT_RETRIEVAL_CASES)
def test_handout_query_retrieval_recall(retriever: HybridRetriever, query: str, expected_pdf_pages: set[int]):
    res = retriever.retrieve(query)
    assert res["gate_passed"], f"False abstention on valid query: {res['gate_reason']}"
    retrieved_pages = {p for c in res["chunks"] for p in c["pdf_pages"]}
    assert expected_pdf_pages & retrieved_pages, (
        f"Expected one of PDF pages {expected_pdf_pages}, got {sorted(retrieved_pages)}"
    )


@pytest.mark.parametrize(
    "query",
    [
        "What is the annual B.Tech tuition fee and hostel mess charge?",
        "What is the campus Wi-Fi password for students?",
        "What is the highest placement package in 2025?",
        "What is the library fine per day for overdue books?",
    ],
)
def test_out_of_scope_queries_trigger_abstention_gate(retriever: HybridRetriever, query: str):
    res = retriever.retrieve(query)
    assert not res["gate_passed"], (
        f"Out-of-scope query bypassed abstention gate! Diagnostics={res['diagnostics']}"
    )
