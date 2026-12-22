"""FastAPI application entrypoint — BM25-first MVP with optional ChromaDB hybrid mode."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.routes import router as api_router
from src.config import BM25_INDEX_PATH, CHUNKS_JSON_PATH, STATIC_DIR, get_settings
from src.llm.groq_client import GroqClient
from src.retrieval.mvp_retriever import BM25OnlyRetriever

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _init_retriever():
    settings = get_settings()
    if settings.retrieval_mode == "hybrid":
        try:
            from src.retrieval.hybrid import HybridRetriever

            retriever = HybridRetriever()
            logger.info("Loaded HybridRetriever (%d chunks)", retriever.total_chunks)
            return retriever, "hybrid"
        except Exception as exc:
            logger.warning("HybridRetriever unavailable (%s); falling back to BM25OnlyRetriever.", exc)

    retriever = BM25OnlyRetriever()
    logger.info("Loaded BM25OnlyRetriever (%d chunks) — instant MVP mode.", retriever.total_chunks)
    return retriever, "bm25"


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.groq_client = GroqClient(settings)
    if CHUNKS_JSON_PATH.exists() and BM25_INDEX_PATH.exists():
        try:
            retriever, active_mode = _init_retriever()
            app.state.retriever = retriever
            app.state.retrieval_mode = active_mode
        except Exception as exc:
            logger.exception("Failed to initialize retriever: %s", exc)
            app.state.retriever = None
            app.state.retrieval_mode = "unavailable"
    else:
        logger.warning("Index files missing. Run `python -m src.ingest.build_index --no-vectors`.")
        app.state.retriever = None
        app.state.retrieval_mode = "unavailable"
    yield


app = FastAPI(
    title="Academic Rules Assistant",
    description="Grounded RAG assistant for KL Deemed to be University Y25 B.Tech. AI & DS Academic Regulations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(path=str(STATIC_DIR / "index.html"), media_type="text/html")
