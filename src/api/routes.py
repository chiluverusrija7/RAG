"""FastAPI route handlers: health, exact 10 official questions, chat/ask, audit, PDF pages."""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from src.api.schemas import (
    ChatRequest,
    ChatResponse,
    CitationOut,
    HealthResponse,
    RetrievedCandidateOut,
)
from src.config import (
    ABSTENTION_MESSAGE,
    AUDIT_JSON_PATH,
    KLH_PDF_PATH,
    PAGE_IMAGES_DIR,
    PROJECT_ROOT,
    get_settings,
)
from src.llm.fallback import build_extractive_fallback
from src.llm.groq_client import GroqClient, GroqServiceError
from src.llm.prompts import SYSTEM_PROMPT, build_answer_user_message
from src.llm.verifier import verify_and_enrich_response
from src.retrieval.rewriter import rewrite_followup

router = APIRouter(prefix="/api")

# Exact verbatim 10 official test queries from specs/Problem_Statement.pdf page 3
OFFICIAL_QUESTIONS = [
    {
        "id": 1,
        "category": "Attendance",
        "question": "What is the minimum attendance needed for course promotion and to write the semester-end exam?",
    },
    {
        "id": 2,
        "category": "Attendance & Marks",
        "question": "I have 78% attendance because of a medical emergency. Can I write the semester-end exam, what must I do, and will I get attendance marks?",
    },
    {
        "id": 3,
        "category": "Assessment",
        "question": "In the College of Engineering, how are marks split between Semester-In and Semester-End evaluation, and what is needed to pass?",
    },
    {
        "id": 4,
        "category": "Grading",
        "question": "Under absolute grading, what letter grade and grade point does 72% get? When can relative grading be used?",
    },
    {
        "id": 5,
        "category": "Degree Class",
        "question": "What are the conditions for First Class with Distinction, and does taking a supplementary exam affect it?",
    },
    {
        "id": 6,
        "category": "Betterment & Honors",
        "question": "Who is eligible for a betterment exam, and how does it affect an Honors degree?",
    },
    {
        "id": 7,
        "category": "Credits",
        "question": "What is the maximum number of credits I can register for in a regular semester and in the summer term?",
    },
    {
        "id": 8,
        "category": "Minor & Double Major",
        "question": "What is the difference between a Minor degree and a Double Major in additional credits required?",
    },
    {
        "id": 9,
        "category": "Malpractice",
        "question": "What are the penalties for copying from unauthorised material and for impersonation in an examination?",
    },
    {
        "id": 10,
        "category": "Branch Transfer",
        "question": "Can I change my branch? Who is eligible, and from which semester does the change take effect?",
    },
]


def _load_audit() -> dict[str, Any] | None:
    if not AUDIT_JSON_PATH.exists():
        return None
    with AUDIT_JSON_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _refresh_groq_client(request: Request) -> tuple[GroqClient, Any]:
    """Re-read .env so pasting GROQ_API_KEY activates Groq immediately without restarting."""
    load_dotenv(PROJECT_ROOT / ".env", override=True)
    fresh = get_settings()
    existing: GroqClient | None = getattr(request.app.state, "groq_client", None)
    if (
        existing is None
        or existing.settings.groq_api_key != fresh.groq_api_key
        or existing.settings.groq_model != fresh.groq_model
    ):
        existing = GroqClient(fresh)
        request.app.state.groq_client = existing
    return existing, fresh


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    groq_client, settings = _refresh_groq_client(request)
    retriever = getattr(request.app.state, "retriever", None)
    retrieval_mode = getattr(request.app.state, "retrieval_mode", "bm25")
    audit = _load_audit()
    pages_rendered = len(list(PAGE_IMAGES_DIR.glob("page_*.png"))) if PAGE_IMAGES_DIR.exists() else 0
    return HealthResponse(
        status="ok",
        index_ready=retriever is not None and retriever.total_chunks > 0,
        retrieval_mode=retrieval_mode,
        chunks_indexed=retriever.total_chunks if retriever else 0,
        pages_rendered=pages_rendered,
        groq_configured=bool(groq_client and groq_client.is_configured),
        groq_model=settings.groq_model,
        embedding_model=settings.embedding_model,
        reranker_enabled=bool(retriever and getattr(retriever, "reranker", None) is not None),
        source_document=KLH_PDF_PATH.name,
        audit_passed=audit.get("all_checks_passed") if audit else None,
    )


@router.get("/official-questions")
def official_questions() -> dict[str, Any]:
    return {"questions": OFFICIAL_QUESTIONS}


@router.get("/suggested-questions")
def suggested_questions() -> dict[str, list[str]]:
    return {"questions": [q["question"] for q in OFFICIAL_QUESTIONS]}


@router.get("/audit")
def get_audit() -> dict[str, Any]:
    audit = _load_audit()
    if audit is None:
        raise HTTPException(status_code=404, detail="Extraction audit report not generated yet.")
    return audit


@router.get("/pages/{pdf_page}")
def get_page_image(pdf_page: int) -> FileResponse:
    if pdf_page < 1 or pdf_page > 28:
        raise HTTPException(status_code=404, detail="PDF page out of range (1–28).")
    img_path = PAGE_IMAGES_DIR / f"page_{pdf_page:02d}.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Rendered page image not found.")
    return FileResponse(path=str(img_path), media_type="image/png")


@router.post("/ask", response_model=ChatResponse)
@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    t0 = time.perf_counter()
    retriever = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Retrieval index is not loaded. Run `python -m src.ingest.build_index --no-vectors`.",
        )

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    groq_client, _ = _refresh_groq_client(request)
    history_dicts = [m.model_dump() for m in payload.history]
    rewritten_query, was_rewritten = rewrite_followup(question, history_dicts, groq_client)

    retrieval_res = retriever.retrieve(rewritten_query)
    chunks = retrieval_res["chunks"]
    candidates_out = [
        RetrievedCandidateOut(
            chunk_id=c["chunk_id"],
            breadcrumb=c["breadcrumb"],
            chunk_type=c["chunk_type"],
            page_range_label=c["page_range_label"],
            primary_pdf_page=c["pdf_pages"][0],
            dense_rank=c.get("dense_rank"),
            dense_score=c.get("dense_score", 0.0),
            bm25_rank=c.get("bm25_rank"),
            bm25_score=c.get("bm25_score", 0.0),
            rrf_score=c.get("rrf_score", 0.0),
            rerank_score=c.get("rerank_score"),
            excerpt=c["text"][:320] + ("…" if len(c["text"]) > 320 else ""),
        )
        for c in chunks
    ]

    # Pre-LLM abstention gate prevents hallucinations on out-of-scope queries
    if not retrieval_res["gate_passed"]:
        elapsed = int((time.perf_counter() - t0) * 1000)
        return ChatResponse(
            answer=ABSTENTION_MESSAGE,
            abstained=True,
            mode="abstention-gate",
            notice="No matching regulation found in KLH_Document.pdf.",
            citations=[],
            rewritten_query=rewritten_query,
            was_rewritten=was_rewritten,
            model_used="abstention-gate",
            latency_ms=elapsed,
            gate_reason=retrieval_res["gate_reason"],
            retrieval_debug=retrieval_res["diagnostics"] if payload.include_debug else {},
            retrieved_candidates=candidates_out if payload.include_debug else [],
        )

    # Safe, honest fallback if GROQ_API_KEY is missing/placeholder
    if not groq_client.is_configured:
        fb = build_extractive_fallback(
            question=question,
            chunks=chunks,
            reason="GROQ_API_KEY is not configured yet in E:\\RAG\\.env",
        )
        elapsed = int((time.perf_counter() - t0) * 1000)
        return ChatResponse(
            answer=fb["answer"],
            abstained=fb["abstained"],
            mode="bm25-extractive-fallback",
            notice=fb["notice"],
            citations=[CitationOut(**c) for c in fb["citations"]],
            rewritten_query=rewritten_query,
            was_rewritten=was_rewritten,
            model_used="bm25-extractive-fallback",
            latency_ms=elapsed,
            gate_reason=retrieval_res["gate_reason"],
            retrieval_debug=retrieval_res["diagnostics"] if payload.include_debug else {},
            retrieved_candidates=candidates_out if payload.include_debug else [],
        )

    user_message = build_answer_user_message(
        question=question,
        chunks=chunks,
        history=history_dicts,
        rewritten_query=rewritten_query,
    )
    try:
        raw_json, model_used = groq_client.generate_structured_answer(
            system_prompt=SYSTEM_PROMPT,
            user_message=user_message,
        )
    except GroqServiceError as exc:
        # Honest fallback on invalid API key, rate limit, timeout, or network error
        err_short = "Groq authentication failed (check API key)" if "401" in str(exc) or "invalid_api_key" in str(exc).lower() else "Groq API was temporarily unavailable"
        fb = build_extractive_fallback(question=question, chunks=chunks, reason=err_short)
        elapsed = int((time.perf_counter() - t0) * 1000)
        return ChatResponse(
            answer=fb["answer"],
            abstained=fb["abstained"],
            mode="bm25-extractive-fallback",
            notice=fb["notice"],
            citations=[CitationOut(**c) for c in fb["citations"]],
            rewritten_query=rewritten_query,
            was_rewritten=was_rewritten,
            model_used="bm25-extractive-fallback",
            latency_ms=elapsed,
            gate_reason=retrieval_res["gate_reason"],
            retrieval_debug={**retrieval_res["diagnostics"], "groq_error_type": err_short}
            if payload.include_debug
            else {},
            retrieved_candidates=candidates_out if payload.include_debug else [],
        )

    verified = verify_and_enrich_response(raw_json, chunks)
    elapsed = int((time.perf_counter() - t0) * 1000)

    return ChatResponse(
        answer=verified["answer"],
        abstained=verified["abstained"],
        mode="groq-live",
        notice="",
        citations=[CitationOut(**c) for c in verified["citations"]],
        history_correction=verified["history_correction"],
        conflicts_noted=verified["conflicts_noted"],
        rewritten_query=rewritten_query,
        was_rewritten=was_rewritten,
        model_used=model_used,
        latency_ms=elapsed,
        gate_reason=retrieval_res["gate_reason"],
        retrieval_debug={
            **retrieval_res["diagnostics"],
            "dropped_citations": verified["dropped_citations"],
        }
        if payload.include_debug
        else {},
        retrieved_candidates=candidates_out if payload.include_debug else [],
    )
