"""High-fidelity PDF extraction for KLH_Document.pdf.

Uses PyMuPDF (fitz) for font/color-aware text, Symbol/Greek glyph preservation,
and PNG page renders, paired with pdfplumber/PyMuPDF table extraction with
merged-header flattening and bounding-box deduplication.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import pdfplumber

from src.config import KLH_PDF_PATH, PAGE_IMAGES_DIR, PROCESSED_DIR, STRUCTURED_JSON_PATH
from src.ingest.audit import SYMBOL_FONT_CHAR_MAP, normalize_text, save_json

IMAGE_SIDECAR_PATH = PROCESSED_DIR / "image_table_transcriptions.json"

HEADER_Y_CUTOFF = 42.0
FOOTER_Y_MARGIN = 42.0
PAGE_RENDER_DPI = 150

# Canonical heading lookup to ensure subtle headings keep clean hierarchy even if colors vary.
MAJOR_SECTION_TITLES = {
    "program educational objectives (peos)",
    "program outcomes & program specific outcomes (po & pso)",
    "program rules & regulations",
}


def _color_rgb(color_int: int) -> tuple[int, int, int]:
    return ((color_int >> 16) & 255, (color_int >> 8) & 255, color_int & 255)


def _is_purple(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return b > 90 and b > g + 40 and r < 110


def _is_orange(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r > 170 and 45 <= g <= 155 and b < 90


def _decode_span_text(span: dict[str, Any]) -> str:
    text = span.get("text", "")
    font_name = span.get("font", "")
    if not text:
        return ""
    if "symbol" in font_name.lower():
        return "".join(SYMBOL_FONT_CHAR_MAP.get(ch, ch) for ch in text)
    # Handle isolated private-use chars in non-Symbol fonts
    out = []
    for ch in text:
        if 0xF000 <= ord(ch) <= 0xF0FF and ch in SYMBOL_FONT_CHAR_MAP:
            out.append(SYMBOL_FONT_CHAR_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    text = str(val).replace("\n", " ")
    text = normalize_text(text)
    return text.replace("|", "\\|").strip()


def _detect_header_rows(rows: list[list[str]]) -> int:
    """Detect whether a table has a 2-row merged header (e.g., PDF p. 12 Assessment table)."""
    if len(rows) < 3:
        return 1
    first = rows[0]
    second = rows[1]
    # If row 1 has empty cells alongside non-empty text like "(A+B)" / "B" in row 2,
    # it's a merged multi-row header.
    has_blank_in_first = any(c == "" for c in first)
    second_has_subheaders = any(
        re.search(r"^\([A-Z]\+[A-Z]\)$|^[A-Z]$|sub|pass|percent", c, re.I) for c in second if c
    )
    second_mostly_empty = sum(1 for c in second if c == "") >= max(1, len(second) // 2)
    if (has_blank_in_first and second_mostly_empty) or (
        second_has_subheaders and any(c == "" for c in second)
    ):
        return 2
    return 1


def _flatten_headers(rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    if not rows:
        return [], []
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    n_hdr = _detect_header_rows(padded)
    if n_hdr == 1:
        return padded[0], padded[1:]

    # Forward-fill merged horizontal headers in row 0
    row0: list[str] = []
    last = ""
    for cell in padded[0]:
        if cell:
            last = cell
        row0.append(last)
    row1 = padded[1]
    # If row 0 started with empty cells, leave label empty until row 1 fills it
    headers: list[str] = []
    for h0, h1 in zip(row0, row1):
        if h0 and h1 and h0 != h1:
            headers.append(f"{h0} — {h1}")
        else:
            headers.append(h1 or h0 or "Column")
    return headers, padded[2:]


def _rows_to_markdown(headers: list[str], body_rows: list[list[str]]) -> str:
    if not headers:
        return ""
    lines = [
        "| " + " | ".join(h if h else f"Col {i+1}" for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in body_rows:
        if not any(cell.strip() for cell in row):
            continue
        padded = row + [""] * (len(headers) - len(row))
        lines.append("| " + " | ".join(padded[: len(headers)]) + " |")
    return "\n".join(lines)


def _strip_leading_prose_rows(cleaned: list[list[str]]) -> list[list[str]]:
    """Drop outer wrapper rows where a single spanning cell holds long paragraph prose."""
    out = list(cleaned)
    while len(out) >= 2:
        non_empty = [c for c in out[0] if c.strip()]
        if len(non_empty) == 1 and (len(non_empty[0]) > 120 or "•" in non_empty[0]):
            out.pop(0)
        else:
            break
    return out


def _is_valid_table_matrix(cleaned: list[list[str]]) -> bool:
    if len(cleaned) < 2:
        return False
    col_count = max(len(r) for r in cleaned)
    if col_count < 2:
        return False
    # Reject degenerate single-cell-per-row boxes that wrap paragraphs
    non_empty_rows = sum(1 for r in cleaned if sum(1 for c in r if c.strip()) >= 2)
    if non_empty_rows < 2:
        return False
    return True


def _load_image_sidecar() -> dict[str, Any]:
    if not IMAGE_SIDECAR_PATH.exists():
        return {"image_tables": [], "inline_glyph_repairs": []}
    with IMAGE_SIDECAR_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _extract_tables_for_page(
    fitz_page: fitz.Page,
    plumber_page: pdfplumber.page.Page,
    pdf_page_num: int,
    printed_page_num: int | None,
    sidecar: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract real structured tables (filtering 1-col prose frames) + raster-image sidecar tables."""
    extracted: list[dict[str, Any]] = []

    # Use PyMuPDF table finder for multi-row merged headers cleanly, plus pdfplumber cross-check
    fitz_tables_obj = None
    try:
        fitz_tables_obj = fitz_page.find_tables()
    except Exception:
        fitz_tables_obj = None

    table_settings = {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 3,
        "join_tolerance": 3,
    }
    plumber_tables = plumber_page.find_tables(table_settings=table_settings) or []

    candidates: list[tuple[str, Any]] = []
    # Prefer pdfplumber candidates that are genuinely >=2 cols; if none valid, try PyMuPDF
    for tbl in plumber_tables:
        raw_m = tbl.extract() or []
        cl = _strip_leading_prose_rows([[_clean_cell(c) for c in row] for row in raw_m])
        cl = [r for r in cl if any(c for c in r)]
        if _is_valid_table_matrix(cl):
            candidates.append(("pdfplumber", (tbl.bbox, cl)))

    if not candidates and fitz_tables_obj:
        for tbl in fitz_tables_obj.tables:
            raw_m = tbl.extract() or []
            cl = _strip_leading_prose_rows([[_clean_cell(c) for c in row] for row in raw_m])
            cl = [r for r in cl if any(c for c in r)]
            if _is_valid_table_matrix(cl):
                candidates.append(("pymupdf", (tbl.bbox, cl)))

    for idx, (engine, (bbox, cleaned)) in enumerate(candidates, start=1):
        headers, body = _flatten_headers(cleaned)
        empty_cells = sum(1 for r in body for c in r if not c.strip())
        md = _rows_to_markdown(headers, body)
        x0, y0, x1, y1 = bbox
        # If we stripped leading prose above the header row on PDF p.12, shrink bbox top
        # so the Assessment prose stays intact in text extraction!
        if pdf_page_num == 12:
            y0 = max(y0, 625.0)
        extracted.append(
            {
                "kind": "table",
                "table_id": f"tbl_p{pdf_page_num:02d}_{idx}",
                "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
                "y0": round(y0, 2),
                "y1": round(y1, 2),
                "rows": len(body),
                "cols": len(headers),
                "headers": headers,
                "empty_cells": empty_cells,
                "engine": engine,
                "text": md,
                "pdf_page": pdf_page_num,
                "printed_page": printed_page_num,
            }
        )

    # Merge raster-image OCR sidecar tables for embedded PNG tables (PDF pp. 4 and 15)
    for itbl in sidecar.get("image_tables", []):
        if itbl["pdf_page"] != pdf_page_num:
            continue
        headers = [_clean_cell(h) for h in itbl["headers"]]
        body = [[_clean_cell(c) for c in row] for row in itbl["rows"]]
        md = _rows_to_markdown(headers, body)
        extracted.append(
            {
                "kind": "table",
                "table_id": itbl["table_id"],
                "bbox": [50.0, itbl["y0"], 530.0, itbl["y1"]],
                "y0": itbl["y0"],
                "y1": itbl["y1"],
                "rows": len(body),
                "cols": len(headers),
                "headers": headers,
                "empty_cells": sum(1 for r in body for c in r if not c.strip()),
                "engine": "vision_ocr_sidecar",
                "source_image": itbl.get("image_file", ""),
                "text": md,
                "pdf_page": pdf_page_num,
                "printed_page": printed_page_num,
            }
        )

    return sorted(extracted, key=lambda t: t["y0"])


def _repair_symbol_font_in_bbox(fitz_page: fitz.Page, md_text: str, bbox: list[float]) -> str:
    """Inspect PyMuPDF spans inside a bbox to confirm μ/σ symbols are preserved cleanly."""
    clip = fitz.Rect(bbox)
    raw = fitz_page.get_text("dict", clip=clip)
    has_mu = False
    has_sigma = False
    for b in raw.get("blocks", []):
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                decoded = _decode_span_text(sp)
                if "μ" in decoded:
                    has_mu = True
                if "σ" in decoded:
                    has_sigma = True
    # Only fix common pdfplumber dropout where 'μ' or 'σ' became empty before 's' or '+'/'-'
    if has_mu:
        md_text = re.sub(r"(?<![A-Za-zμ])\+0\.50", "μ+0.50", md_text)
        md_text = re.sub(r"(?<![A-Za-zμ])-0\.50", "μ-0.50", md_text)
        md_text = re.sub(r"(?<![A-Za-zμ])-1\.00", "μ-1.00", md_text)
        md_text = re.sub(r"(?<![A-Za-zμ])-1\.25", "μ-1.25", md_text)
        md_text = re.sub(r"(?<![A-Za-zμ])-1\.50", "μ-1.50", md_text)
    if has_sigma:
        md_text = re.sub(r"(1\.50|0\.50|1\.00|1\.25)(?!\s*σ)(?=\s*[<>=≤≥,)]|\s*$)", r"\1σ", md_text)
    return md_text


def _point_in_any_bbox(x: float, y: float, bboxes: list[list[float]], pad: float = 2.0) -> bool:
    for x0, y0, x1, y1 in bboxes:
        if (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad):
            return True
    return False


def _detect_printed_page(fitz_page: fitz.Page, pdf_page_num: int) -> int | None:
    """Extract printed page number from the top-right header area."""
    w = fitz_page.rect.width
    header_rect = fitz.Rect(w * 0.72, 0, w, HEADER_Y_CUTOFF)
    txt = fitz_page.get_text("text", clip=header_rect).strip()
    nums = re.findall(r"\b(\d{1,3})\b", txt)
    if nums:
        return int(nums[-1])
    return pdf_page_num + 1


def _classify_line(
    text: str,
    max_size: float,
    is_bold: bool,
    dominant_rgb: tuple[int, int, int],
) -> str:
    clean = text.strip()
    if not clean:
        return "empty"
    if _is_purple(dominant_rgb) or clean.lower() in MAJOR_SECTION_TITLES:
        return "h1"
    if _is_orange(dominant_rgb):
        return "h2"
    # Bold short subheading ending in colon (or explicit grading/offense headers)
    if is_bold and len(clean) <= 90:
        if clean.endswith(":") and not clean.startswith("Q:") and not clean.startswith("A:"):
            return "h3"
        if re.match(r"^(?:\([ivx]+\)|(?:First|Second|Third)\s+Offense|Repeated Violations|Academic Counselling|Career Counselling|Psychological Counselling|Make-up Exams|Remedial Exams|Credit Transfer)", clean, re.I):
            return "h3"
        if max_size >= 11.5:
            return "h2"
    return "text"


def _extract_text_blocks(
    fitz_page: fitz.Page,
    table_bboxes: list[list[float]],
    pdf_page_num: int,
    printed_page_num: int | None,
) -> list[dict[str, Any]]:
    page_height = fitz_page.rect.height
    raw = fitz_page.get_text("dict")
    lines_out: list[dict[str, Any]] = []

    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for ln in block.get("lines", []):
            x0, y0, x1, y1 = ln["bbox"]
            cy = (y0 + y1) / 2.0
            cx = (x0 + x1) / 2.0
            # Skip running header & footer
            if cy < HEADER_Y_CUTOFF or cy > (page_height - FOOTER_Y_MARGIN):
                continue
            # Skip text already captured inside structured table bboxes
            if _point_in_any_bbox(cx, cy, table_bboxes, pad=1.5):
                continue

            parts: list[str] = []
            max_size = 0.0
            bold_chars = 0
            total_chars = 0
            color_votes: dict[tuple[int, int, int], int] = {}
            for sp in ln.get("spans", []):
                decoded = _decode_span_text(sp)
                if not decoded:
                    continue
                parts.append(decoded)
                n_ch = len(decoded.strip())
                if n_ch == 0:
                    continue
                total_chars += n_ch
                size = float(sp.get("size", 10.0))
                if size > max_size:
                    max_size = size
                font_low = sp.get("font", "").lower()
                flags = int(sp.get("flags", 0))
                if (flags & 16) or "bold" in font_low or "demi" in font_low:
                    bold_chars += n_ch
                rgb = _color_rgb(int(sp.get("color", 0)))
                color_votes[rgb] = color_votes.get(rgb, 0) + n_ch

            line_text = normalize_text("".join(parts))
            if not line_text or line_text in {"•", "·", "◦", "-", "–"}:
                continue

            # Repair missing spaces right after bullet glyph
            line_text = re.sub(r"^•(?=\S)", "• ", line_text)
            is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.72
            dominant_rgb = max(color_votes.items(), key=lambda kv: kv[1])[0] if color_votes else (0, 0, 0)
            kind = _classify_line(line_text, max_size, is_bold, dominant_rgb)

            lines_out.append(
                {
                    "kind": kind,
                    "text": line_text,
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "y1": round(y1, 2),
                    "is_bold": is_bold,
                    "starts_bold": bool(
                        ln.get("spans")
                        and (
                            (int(ln["spans"][0].get("flags", 0)) & 16)
                            or "bold" in ln["spans"][0].get("font", "").lower()
                        )
                    ),
                    "pdf_page": pdf_page_num,
                    "printed_page": printed_page_num,
                }
            )

    # Sort top-to-bottom, left-to-right
    lines_out.sort(key=lambda item: (round(item["y0"], 1), round(item["x0"], 1)))

    # Merge adjacent lines belonging to the same paragraph/bullet while keeping headings separate
    merged: list[dict[str, Any]] = []
    for ln in lines_out:
        if ln["kind"] in {"h1", "h2", "h3"}:
            merged.append(ln)
            continue

        is_new_para = (
            not merged
            or merged[-1]["kind"] != "text"
            or ln["text"].startswith(("•", "Q:", "A:", "(a)", "(b)", "(c)", "(d)", "(e)", "Clause "))
            or (ln["y0"] - merged[-1]["y1"]) > 9.5
            or bool(re.match(r"^(?:Note:|Penalty:|Q\s*:|A\s*:|Clause\s+\d+:)", ln["text"]))
        )
        # In Terminology/Glossary, a line starting with bold "Term:" starts a new paragraph
        if (
            not is_new_para
            and ln["starts_bold"]
            and ":" in ln["text"][:60]
            and abs(ln["x0"] - merged[-1]["x0"]) <= 12
        ):
            is_new_para = True

        # Start a new bullet item when horizontal indent jumps significantly
        if not is_new_para and abs(ln["x0"] - merged[-1]["x0"]) > 20 and ln["y0"] - merged[-1]["y1"] > 4:
            is_new_para = True

        if is_new_para:
            merged.append(ln)
        else:
            prev = merged[-1]["text"]
            nxt = ln["text"]
            if prev.endswith("-") and not prev.endswith(" -"):
                merged[-1]["text"] = normalize_text(prev + nxt)
            else:
                merged[-1]["text"] = normalize_text(prev + " " + nxt)
            merged[-1]["y1"] = ln["y1"]

    return merged


def extract_pdf(
    pdf_path: Path = KLH_PDF_PATH,
    images_dir: Path = PAGE_IMAGES_DIR,
    render_images: bool = True,
) -> list[dict[str, Any]]:
    """Extract all 28 pages of KLH_Document.pdf into ordered structured blocks."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Knowledge source PDF not found: {pdf_path}")

    images_dir.mkdir(parents=True, exist_ok=True)
    sidecar = _load_image_sidecar()
    pages_data: list[dict[str, Any]] = []

    with fitz.open(str(pdf_path)) as doc, pdfplumber.open(str(pdf_path)) as plumber_doc:
        for idx in range(len(doc)):
            pdf_page_num = idx + 1
            fitz_page = doc[idx]
            plumber_page = plumber_doc.pages[idx]

            printed_page_num = _detect_printed_page(fitz_page, pdf_page_num)

            image_rel = f"/api/pages/{pdf_page_num}"
            if render_images:
                img_path = images_dir / f"page_{pdf_page_num:02d}.png"
                pix = fitz_page.get_pixmap(dpi=PAGE_RENDER_DPI, alpha=False)
                pix.save(str(img_path))

            tables = _extract_tables_for_page(
                fitz_page, plumber_page, pdf_page_num, printed_page_num, sidecar
            )
            table_bboxes = [t["bbox"] for t in tables]
            text_blocks = _extract_text_blocks(
                fitz_page, table_bboxes, pdf_page_num, printed_page_num
            )

            # Restore inline embedded Greek glyph images (μ, σ on PDF p. 15)
            for repair in sidecar.get("inline_glyph_repairs", []):
                if repair["pdf_page"] != pdf_page_num:
                    continue
                for tb in text_blocks:
                    if repair["match"] in tb["text"] and repair["replacement"] not in tb["text"]:
                        tb["text"] = tb["text"].replace(repair["match"], repair["replacement"])

            combined = sorted(text_blocks + tables, key=lambda b: b["y0"])
            pages_data.append(
                {
                    "pdf_page": pdf_page_num,
                    "printed_page": printed_page_num,
                    "width": round(fitz_page.rect.width, 2),
                    "height": round(fitz_page.rect.height, 2),
                    "image_path": image_rel,
                    "blocks": combined,
                }
            )

    save_json(STRUCTURED_JSON_PATH, pages_data)
    return pages_data


if __name__ == "__main__":
    data = extract_pdf()
    print(f"Extracted {len(data)} pages -> {STRUCTURED_JSON_PATH}")
    total_tbl = sum(1 for p in data for b in p["blocks"] if b["kind"] == "table")
    print(f"Total tables extracted: {total_tbl}")
