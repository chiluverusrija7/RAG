"""Section-aware, cross-page-continuous chunker for KLH_Document.pdf."""

from __future__ import annotations

import re
from typing import Any

from src.config import CHUNKS_JSON_PATH
from src.ingest.audit import normalize_text, save_json

MAX_PROSE_WORDS = 360
OVERLAP_WORDS = 65


def _format_page_range(pdf_pages: list[int], printed_pages: list[int]) -> str:
    pdf_uniq = sorted(set(pdf_pages))
    pr_uniq = sorted(set(p for p in printed_pages if p is not None))

    def _rng(nums: list[int]) -> str:
        if not nums:
            return "?"
        if len(nums) == 1:
            return str(nums[0])
        if nums[-1] - nums[0] == len(nums) - 1:
            return f"{nums[0]}–{nums[-1]}"
        return ", ".join(str(n) for n in nums)

    pr_prefix = "pp." if len(pr_uniq) > 1 else "p."
    pdf_prefix = "pp." if len(pdf_uniq) > 1 else "p."
    return f"Printed {pr_prefix} {_rng(pr_uniq)} (PDF {pdf_prefix} {_rng(pdf_uniq)})"


def _make_chunk(
    idx: int,
    h1: str,
    h2: str,
    h3: str,
    chunk_type: str,
    text: str,
    pdf_pages: list[int],
    printed_pages: list[int],
    table_id: str | None = None,
) -> dict[str, Any]:
    parts = [p for p in (h2 or h1, h3) if p]
    breadcrumb = " > ".join(parts) if parts else "KLH Regulations"
    section = h2 or h1 or "General Regulations"
    subsection = h3 or ""
    pdf_uniq = sorted(set(pdf_pages))
    pr_uniq = sorted(set(p for p in printed_pages if p is not None))
    page_label = _format_page_range(pdf_uniq, pr_uniq)
    clean_text = normalize_text(text)
    primary_pdf = pdf_uniq[0]
    chunk_id = f"klh_p{primary_pdf:02d}_c{idx:03d}"
    embedding_text = f"[{breadcrumb} | {page_label}]\n{clean_text}"
    return {
        "chunk_id": chunk_id,
        "section": section,
        "subsection": subsection,
        "h1": h1,
        "breadcrumb": breadcrumb,
        "chunk_type": chunk_type,
        "table_id": table_id,
        "has_table": chunk_type == "table" or "|" in clean_text and "---" in clean_text,
        "pdf_pages": pdf_uniq,
        "printed_pages": pr_uniq,
        "page_range_label": page_label,
        "text": clean_text,
        "embedding_text": embedding_text,
        "word_count": len(clean_text.split()),
    }


def _word_overlap_tail(blocks: list[dict[str, Any]], max_words: int = OVERLAP_WORDS) -> list[dict[str, Any]]:
    tail: list[dict[str, Any]] = []
    words = 0
    for b in reversed(blocks):
        w = len(b["text"].split())
        if tail and words + w > max_words:
            break
        tail.insert(0, b)
        words += w
    return tail


def build_chunks(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert extracted page blocks into section-aware chunks spanning page breaks."""
    chunks: list[dict[str, Any]] = []
    idx = 1

    # Flatten into one continuous logical document stream
    stream: list[dict[str, Any]] = []
    for page in pages:
        for block in page["blocks"]:
            stream.append(block)

    # First pass: group blocks into hierarchical section segments
    segments: list[dict[str, Any]] = []
    h1 = ""
    h2 = ""
    h3 = ""
    current_blocks: list[dict[str, Any]] = []

    def flush_segment() -> None:
        nonlocal current_blocks
        if current_blocks:
            segments.append({"h1": h1, "h2": h2, "h3": h3, "blocks": current_blocks})
            current_blocks = []

    for b in stream:
        kind = b["kind"]
        if kind == "h1":
            flush_segment()
            h1 = b["text"].strip()
            h2 = ""
            h3 = ""
        elif kind == "h2":
            flush_segment()
            h2 = b["text"].strip()
            h3 = ""
        elif kind == "h3":
            flush_segment()
            h3 = b["text"].rstrip(":").strip()
        else:
            current_blocks.append(b)
    flush_segment()

    # Keep grading intro/footnote context to attach to PDF p. 15 table chunks
    grading_intro = ""
    grading_footnote = ""
    for seg in segments:
        if "grading process" in (seg["h2"] or "").lower():
            for b in seg["blocks"]:
                if b["kind"] != "table":
                    if "relative grading is only applicable" in b["text"].lower():
                        grading_intro = b["text"]
                    elif "mean mark of the class" in b["text"].lower():
                        grading_footnote = b["text"]

    # Second pass: chunk each segment according to its semantic structure
    for seg in segments:
        s_h1, s_h2, s_h3 = seg["h1"], seg["h2"], seg["h3"]
        blocks = seg["blocks"]
        h2_low = s_h2.lower()

        # 1. Malpractice penalty policy: keep every Clause N paired with its Penalty across page breaks
        if "malpractice penalty" in h2_low:
            clause_buf: list[dict[str, Any]] = []
            for b in blocks:
                if re.match(r"^Clause\s+\d+\s*:", b["text"]) and clause_buf:
                    text = "\n".join(x["text"] for x in clause_buf)
                    chunks.append(
                        _make_chunk(
                            idx, s_h1, s_h2, s_h3, "clause", text,
                            [x["pdf_page"] for x in clause_buf],
                            [x["printed_page"] for x in clause_buf],
                        )
                    )
                    idx += 1
                    clause_buf = [b]
                else:
                    clause_buf.append(b)
            if clause_buf:
                text = "\n".join(x["text"] for x in clause_buf)
                chunks.append(
                    _make_chunk(
                        idx, s_h1, s_h2, s_h3, "clause", text,
                        [x["pdf_page"] for x in clause_buf],
                        [x["printed_page"] for x in clause_buf],
                    )
                )
                idx += 1
            continue

        # 2. FAQs: each Q/A pair kept strictly atomic
        if "faq" in h2_low:
            q_buf: list[dict[str, Any]] = []
            for b in blocks:
                if re.match(r"^Q\s*:", b["text"]) and q_buf:
                    text = "\n".join(x["text"] for x in q_buf)
                    chunks.append(
                        _make_chunk(
                            idx, s_h1, s_h2, s_h3, "faq", text,
                            [x["pdf_page"] for x in q_buf],
                            [x["printed_page"] for x in q_buf],
                        )
                    )
                    idx += 1
                    q_buf = [b]
                else:
                    q_buf.append(b)
            if q_buf:
                text = "\n".join(x["text"] for x in q_buf)
                chunks.append(
                    _make_chunk(
                        idx, s_h1, s_h2, s_h3, "faq", text,
                        [x["pdf_page"] for x in q_buf],
                        [x["printed_page"] for x in q_buf],
                    )
                )
                idx += 1
            continue

        # 3. Terminology: group 2-3 consecutive definitions atomically (~200-260 words max)
        if "terminology" in h2_low:
            buf: list[dict[str, Any]] = []
            words = 0
            for b in blocks:
                w = len(b["text"].split())
                if buf and (words + w > 240 or len(buf) >= 4):
                    text = "\n\n".join(x["text"] for x in buf)
                    chunks.append(
                        _make_chunk(
                            idx, s_h1, s_h2, s_h3, "glossary", text,
                            [x["pdf_page"] for x in buf],
                            [x["printed_page"] for x in buf],
                        )
                    )
                    idx += 1
                    buf = [b]
                    words = w
                else:
                    buf.append(b)
                    words += w
            if buf:
                text = "\n\n".join(x["text"] for x in buf)
                chunks.append(
                    _make_chunk(
                        idx, s_h1, s_h2, s_h3, "glossary", text,
                        [x["pdf_page"] for x in buf],
                        [x["printed_page"] for x in buf],
                    )
                )
                idx += 1
            continue

        # 4. General sections: keep tables atomic (with nearby caption/context), overlap long prose
        prose_buf: list[dict[str, Any]] = []
        prose_words = 0

        def flush_prose(keep_overlap: bool = False) -> None:
            nonlocal idx, prose_buf, prose_words
            if not prose_buf:
                return
            text = "\n".join(x["text"] for x in prose_buf)
            chunks.append(
                _make_chunk(
                    idx, s_h1, s_h2, s_h3, "prose", text,
                    [x["pdf_page"] for x in prose_buf],
                    [x["printed_page"] for x in prose_buf],
                )
            )
            idx += 1
            if keep_overlap:
                prose_buf = _word_overlap_tail(prose_buf, OVERLAP_WORDS)
                prose_words = sum(len(x["text"].split()) for x in prose_buf)
            else:
                prose_buf = []
                prose_words = 0

        for b in blocks:
            if b["kind"] == "table":
                # Keep small preceding caption lines attached to table
                caption = ""
                if prose_buf and prose_words <= 70:
                    caption = "\n".join(x["text"] for x in prose_buf)
                    pdf_ps = [x["pdf_page"] for x in prose_buf] + [b["pdf_page"]]
                    pr_ps = [x["printed_page"] for x in prose_buf] + [b["printed_page"]]
                    prose_buf = []
                    prose_words = 0
                else:
                    flush_prose(keep_overlap=False)
                    pdf_ps = [b["pdf_page"]]
                    pr_ps = [b["printed_page"]]

                parts: list[str] = []
                if "grading process" in h2_low and grading_intro:
                    parts.append(grading_intro)
                if caption:
                    parts.append(caption)
                parts.append(b["text"])
                if "relative grading" in (s_h3 or "").lower() and grading_footnote:
                    parts.append(grading_footnote)

                chunks.append(
                    _make_chunk(
                        idx, s_h1, s_h2, s_h3, "table", "\n\n".join(parts),
                        pdf_ps, pr_ps, table_id=b.get("table_id"),
                    )
                )
                idx += 1
                continue

            w = len(b["text"].split())
            if prose_buf and (prose_words + w > MAX_PROSE_WORDS):
                flush_prose(keep_overlap=True)
            prose_buf.append(b)
            prose_words += w

        flush_prose(keep_overlap=False)

    # Also ensure every PO/PSO or long Degree Matrix chunk stays searchable; re-number IDs cleanly
    save_json(CHUNKS_JSON_PATH, chunks)
    return chunks
