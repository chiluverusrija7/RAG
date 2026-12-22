"""Automated tests verifying PDF extraction, table recovery, symbols, and cross-page continuity."""

from __future__ import annotations

import json

from src.config import AUDIT_JSON_PATH, CHUNKS_JSON_PATH, PAGE_IMAGES_DIR, STRUCTURED_JSON_PATH


def _load_json(path):
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_all_28_pages_extracted_and_mapped():
    pages = _load_json(STRUCTURED_JSON_PATH)
    assert len(pages) == 28
    for p in pages:
        assert p["printed_page"] == p["pdf_page"] + 1
        assert len(p["blocks"]) >= 1


def test_all_28_page_images_rendered():
    imgs = sorted(PAGE_IMAGES_DIR.glob("page_*.png"))
    assert len(imgs) == 28


def test_six_tables_and_critical_structures_present():
    audit = _load_json(AUDIT_JSON_PATH)
    assert audit["total_tables_extracted"] >= 6, audit["tables"]
    assert audit["checks"]["degree_matrix_p4_present"]
    assert audit["checks"]["assessment_table_p12_present"]
    assert audit["checks"]["grading_tables_p15_both_present"]


def test_zero_replacement_chars_and_symbols_preserved():
    audit = _load_json(AUDIT_JSON_PATH)
    assert audit["checks"]["zero_replacement_chars"], audit["replacement_char_pdf_pages"]
    assert audit["checks"]["mu_sigma_preserved_p15"], audit["symbols_detected_pdf_pages"]


def test_grading_tables_content_present_in_chunks():
    chunks = _load_json(CHUNKS_JSON_PATH)
    p15_tables = [c for c in chunks if c["chunk_type"] == "table" and 15 in c["pdf_pages"]]
    combined = "\n".join(c["text"] for c in p15_tables)
    assert "Very Good" in combined and "70" in combined and "79" in combined
    assert "μ" in combined and "σ" in combined


def test_assessment_table_headers_and_values():
    chunks = _load_json(CHUNKS_JSON_PATH)
    p12_tables = [c for c in chunks if c["chunk_type"] == "table" and 12 in c["pdf_pages"]]
    assert p12_tables, "Missing PDF p. 12 table chunk"
    text = p12_tables[0]["text"]
    assert "College of Engineering" in text
    assert "60" in text and "40" in text


def test_malpractice_clause_3_stitched_with_penalty():
    chunks = _load_json(CHUNKS_JSON_PATH)
    c3 = [c for c in chunks if "Clause 3" in c["text"] and "Copying from any unauthorized" in c["text"]]
    assert c3, "Clause 3 not found"
    assert "Penalty" in c3[0]["text"] and "1000" in c3[0]["text"]
    assert 20 in c3[0]["pdf_pages"] and 21 in c3[0]["pdf_pages"]


def test_source_pdf_is_only_klh_document():
    audit = _load_json(AUDIT_JSON_PATH)
    assert "KLH_Document.pdf" in audit["source_pdf"]
    chunks = _load_json(CHUNKS_JSON_PATH)
    joined = " ".join(c["text"] for c in chunks)
    assert "GENesis AI 1.0 Hackathon" not in joined
