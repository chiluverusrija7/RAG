"""Pydantic request and response schemas for the Academic Rules Assistant API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=20000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    include_debug: bool = True


class CitationOut(BaseModel):
    chunk_id: str
    section: str
    subsection: str = ""
    breadcrumb: str
    chunk_type: str
    printed_pages: list[int]
    pdf_pages: list[int]
    primary_pdf_page: int
    page_range_label: str
    quote: str = ""
    text: str
    image_url: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class RetrievedCandidateOut(BaseModel):
    chunk_id: str
    breadcrumb: str
    chunk_type: str
    page_range_label: str
    primary_pdf_page: int
    dense_rank: int | None = None
    dense_score: float = 0.0
    bm25_rank: int | None = None
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    abstained: bool
    mode: str = "groq-live"
    notice: str = ""
    citations: list[CitationOut]
    history_correction: str = ""
    conflicts_noted: str = ""
    rewritten_query: str = ""
    was_rewritten: bool = False
    model_used: str = ""
    latency_ms: int = 0
    gate_reason: str = ""
    retrieval_debug: dict[str, Any] = Field(default_factory=dict)
    retrieved_candidates: list[RetrievedCandidateOut] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    retrieval_mode: str = "bm25"
    chunks_indexed: int
    pages_rendered: int
    groq_configured: bool
    groq_model: str
    embedding_model: str
    reranker_enabled: bool
    source_document: str
    audit_passed: bool | None = None
