"""End-to-end offline indexing CLI: extract PDF -> audit -> chunk -> ChromaDB + BM25."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from src.config import (
    AUDIT_JSON_PATH,
    BM25_INDEX_PATH,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    KLH_PDF_PATH,
    PAGE_IMAGES_DIR,
    get_settings,
)
from src.ingest.audit import save_json, validate_and_build_audit
from src.ingest.chunker import build_chunks
from src.ingest.extract import extract_pdf
from src.retrieval.bm25 import BM25Retriever


def build_all(render_images: bool = True, rebuild_vectors: bool = True) -> dict:
    settings = get_settings()

    print(f"[1/4] Extracting {KLH_PDF_PATH.name} (ONLY indexed knowledge source)...")
    pages = extract_pdf(KLH_PDF_PATH, PAGE_IMAGES_DIR, render_images=render_images)

    print("[2/4] Section-aware chunking with cross-page stitching...")
    chunks = build_chunks(pages)

    print("[3/4] Running completeness & symbol audit...")
    audit = validate_and_build_audit(pages, chunks=chunks, pdf_path=KLH_PDF_PATH)
    save_json(AUDIT_JSON_PATH, audit)
    print(f"      Pages: {audit['total_pdf_pages']} | Tables: {audit['total_tables_extracted']} | Chunks: {len(chunks)}")
    print(f"      Audit passed: {audit['all_checks_passed']} | Checks: {audit['checks']}")

    print("[4/4] Building BM25 index" + (" + persistent ChromaDB..." if rebuild_vectors else "..."))
    bm25 = BM25Retriever.build(chunks)
    bm25.save(BM25_INDEX_PATH)

    if rebuild_vectors:
        import chromadb

        from src.retrieval.embeddings import EmbeddingProvider

        if CHROMA_DIR.exists():
            shutil.rmtree(CHROMA_DIR)
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)

        embedder = EmbeddingProvider(settings.embedding_model)
        print(f"      Embedding backend: {embedder.backend} ({embedder.active_model})")
        texts = [c["embedding_text"] for c in chunks]
        embeddings = embedder.encode_documents(texts, batch_size=32)

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={
                "hnsw:space": "cosine",
                "source": KLH_PDF_PATH.name,
                "embedding_backend": embedder.backend,
                "embedding_model": embedder.active_model,
            },
        )
        collection.add(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["text"] for c in chunks],
            metadatas=[
                {
                    "section": c["section"],
                    "subsection": c["subsection"],
                    "breadcrumb": c["breadcrumb"],
                    "chunk_type": c["chunk_type"],
                    "page_range_label": c["page_range_label"],
                    "pdf_pages": ",".join(str(p) for p in c["pdf_pages"]),
                    "printed_pages": ",".join(str(p) for p in c["printed_pages"]),
                    "table_id": c["table_id"] or "",
                    "has_table": bool(c["has_table"]),
                }
                for c in chunks
            ],
        )
        print(f"      Stored {collection.count()} vectors in {CHROMA_DIR}")

    return audit


if __name__ == "__main__":
    no_vec = "--no-vectors" in sys.argv
    no_img = "--no-images" in sys.argv
    build_all(render_images=not no_img, rebuild_vectors=not no_vec)
