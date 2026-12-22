"""Central configuration for the KLH Academic Rules RAG Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Directories & Source Files
DATA_DIR = PROJECT_ROOT / "data"
SPECS_DIR = PROJECT_ROOT / "specs"
PROCESSED_DIR = DATA_DIR / "processed"
PAGE_IMAGES_DIR = PROCESSED_DIR / "page_images"
CHROMA_DIR = DATA_DIR / "chroma_db"
STATIC_DIR = PROJECT_ROOT / "static"
DOCS_DIR = PROJECT_ROOT / "docs"

# ONLY knowledge source indexed into ChromaDB / BM25
KLH_PDF_PATH = DATA_DIR / "KLH_Document.pdf"
PROBLEM_STATEMENT_PDF_PATH = SPECS_DIR / "Problem_Statement.pdf"  # Requirements/eval only

# Processed Artifacts
STRUCTURED_JSON_PATH = PROCESSED_DIR / "klh_structured.json"
AUDIT_JSON_PATH = PROCESSED_DIR / "extraction_audit.json"
CHUNKS_JSON_PATH = PROCESSED_DIR / "chunks.json"
BM25_INDEX_PATH = DATA_DIR / "bm25_index.pkl"

CHROMA_COLLECTION_NAME = "klh_y25_aids_regulations"
ABSTENTION_MESSAGE = (
    "This information is not available in the provided KLH Y25 B.Tech. "
    "Artificial Intelligence and Data Science academic regulations."
)


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Groq API
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    )
    groq_rewrite_model: str = field(
        default_factory=lambda: os.getenv("GROQ_REWRITE_MODEL", "openai/gpt-oss-20b").strip()
    )
    groq_fallback_model: str = field(
        default_factory=lambda: os.getenv("GROQ_FALLBACK_MODEL", "llama-3.1-8b-instant").strip()
    )
    groq_reasoning_effort: str = field(
        default_factory=lambda: os.getenv("GROQ_REASONING_EFFORT", "low").strip().lower()
    )
    groq_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("GROQ_TIMEOUT_SECONDS", "45"))
    )
    groq_max_retries: int = field(
        default_factory=lambda: int(os.getenv("GROQ_MAX_RETRIES", "2"))
    )

    # Embeddings & Reranker
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    )
    enable_reranker: bool = field(default_factory=lambda: _env_bool("ENABLE_RERANKER", False))
    reranker_model: str = field(
        default_factory=lambda: os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ).strip()
    )

    # Hybrid Retrieval & Abstention Thresholds
    dense_top_k: int = field(default_factory=lambda: int(os.getenv("DENSE_TOP_K", "15")))
    bm25_top_k: int = field(default_factory=lambda: int(os.getenv("BM25_TOP_K", "15")))
    final_top_k: int = field(default_factory=lambda: int(os.getenv("FINAL_TOP_K", "8")))
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    dense_weight: float = field(default_factory=lambda: float(os.getenv("DENSE_WEIGHT", "0.55")))
    bm25_weight: float = field(default_factory=lambda: float(os.getenv("BM25_WEIGHT", "0.45")))

    # Abstention Gate (calibrated during Phase 3 testing)
    min_rerank_score: float = field(default_factory=lambda: float(os.getenv("MIN_RERANK_SCORE", "-2.5")))
    min_dense_similarity: float = field(
        default_factory=lambda: float(os.getenv("MIN_DENSE_SIMILARITY", "0.48"))
    )
    min_combined_bm25_zero_dense: float = field(
        default_factory=lambda: float(os.getenv("MIN_COMBINED_BM25_ZERO_DENSE", "0.58"))
    )

    # Retrieval mode: "bm25" (instant MVP) or "hybrid" (ChromaDB + BM25)
    retrieval_mode: str = field(
        default_factory=lambda: os.getenv("RETRIEVAL_MODE", "bm25").strip().lower()
    )

    # Server
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1").strip())
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))

    @property
    def has_groq_key(self) -> bool:
        placeholders = {
            "",
            "your_groq_api_key_here",
            "PASTE_YOUR_GROQ_API_KEY_HERE",
        }
        return self.groq_api_key not in placeholders and not self.groq_api_key.startswith("PASTE_")


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return Settings()
