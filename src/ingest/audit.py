"""Deterministic normalization and audit reporting for extracted KLH regulations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

# Targeted repair ONLY for PDF soft-hyphen / replacement-char artifacts observed in KLH_Document.pdf.
# Never alters factual content, numbers, or original document inconsistencies/typos.
KNOWN_HYPHEN_REPAIRS = {
    "problem\ufffdsolving": "problem-solving",
    "two\ufffdweeks": "two-weeks",
    "real\ufffdworld": "real-world",
    "semester\ufffdend": "semester-end",
    "re\ufffdexamination": "re-examination",
    "Mentor\ufffdMentee": "Mentor-Mentee",
    "goal\ufffdsetting": "goal-setting",
    "Vice\ufffdChancellor": "Vice-Chancellor",
    "Retrieval\ufffdAugmented": "Retrieval-Augmented",
    "long\ufffdterm": "long-term",
    "co\ufffdcurricular": "co-curricular",
    "in\ufffdsemester": "in-semester",
}

# Known source-document inconsistencies preserved verbatim (informational audit registry only).
KNOWN_SOURCE_INCONSISTENCIES = [
    {
        "topic": "Recommended semester credit load",
        "details": "Registration Process states '22-24' (Printed p. 6 / PDF p. 5) vs FAQs stating '20 to 24 credits' (Printed p. 29 / PDF p. 28).",
    },
    {
        "topic": "Semester duration",
        "details": "Program Structure states 'approximately 20 weeks' (Printed p. 4 / PDF p. 3) vs Terminology stating '15+1 weeks ... normally 90 working days' (Printed p. 27 / PDF p. 26).",
    },
    {
        "topic": "Summer term window",
        "details": "Program Structure states 'May to June' (Printed p. 4 / PDF p. 3) vs Terminology stating 'May to July' (Printed p. 27 / PDF p. 26).",
    },
    {
        "topic": "Attendance below 75%",
        "details": "Attendance policy allows marginal cases slightly below 75% to be considered by VC-headed condonation board (Printed p. 12 / PDF p. 11) vs FAQs stating falling below 75% will detain the student (Printed p. 28 / PDF p. 27).",
    },
    {
        "topic": "Semester-In re-evaluation authority",
        "details": "Bullet 4 mentions 'course coordinator' while bullet 9 mentions 'Controller of Examinations' (both Printed p. 14 / PDF p. 13).",
    },
    {
        "topic": "Acronym drift (MEES vs MEME)",
        "details": "Multiple Entry and Exit System is abbreviated 'MEES' (Printed p. 10 / PDF p. 9) vs 'MEME' in Terminology (Printed p. 26 / PDF p. 25).",
    },
    {
        "topic": "Re-registration & SIL definitions",
        "details": "Re-registration covers grade improvement with Dean approval (Printed pp. 6, 17) vs detained courses in summer term (Terminology, Printed p. 27). SIL description differs between Printed p. 8 and Printed p. 27.",
    },
    {
        "topic": "Source typos & truncated sentence",
        "details": "Minor typos preserved verbatim: 'Exanimation' (Printed p. 13), '2ndsemester' (Printed p. 11), 'physiological status' (Printed p. 21), and truncated FAQ sentence on Printed p. 29 ('In Similarly, a student may also register for credits lower than.').",
    },
]

# Symbol-font / Private-Use-Area Greek letter mappings common in Word->PDF exports.
SYMBOL_FONT_CHAR_MAP = {
    "m": "μ",
    "s": "σ",
    "³": "≥",
    "£": "≤",
    "\uf06d": "μ",
    "\uf073": "σ",
    "\uf0b3": "≥",
    "\uf0a3": "≤",
    "\uf0b7": "•",
}


def normalize_text(text: str) -> str:
    """Fix encoding hyphen artifacts and normalize whitespace without changing facts."""
    if not text:
        return ""
    for bad, good in KNOWN_HYPHEN_REPAIRS.items():
        text = text.replace(bad, good)
    # Repair soft hyphens and stray replacement characters between word characters.
    text = text.replace("\xad", "-")
    text = re.sub(r"(?<=[A-Za-z])\ufffd(?=[A-Za-z])", "-", text)
    text = text.replace("\ufffd", "")
    # Private-use Greek symbols if any survived
    for pua, glyph in SYMBOL_FONT_CHAR_MAP.items():
        if ord(pua) >= 0xF000:
            text = text.replace(pua, glyph)
    # Collapse horizontal runs of spaces/tabs (preserve newlines).
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def validate_and_build_audit(
    pages: list[dict[str, Any]],
    chunks: list[dict[str, Any]] | None = None,
    pdf_path: Path | None = None,
) -> dict[str, Any]:
    """Generate comprehensive extraction and integrity audit report."""
    page_map: list[dict[str, Any]] = []
    tables_summary: list[dict[str, Any]] = []
    replacement_char_pages: list[int] = []
    low_text_pages: list[int] = []
    symbol_pages: dict[str, list[int]] = {"μ": [], "σ": [], "≥": [], "≤": [], "%": []}

    for page in pages:
        pdf_p = page["pdf_page"]
        printed_p = page["printed_page"]
        full_text = "\n".join(b["text"] for b in page["blocks"])
        page_map.append(
            {
                "pdf_page": pdf_p,
                "printed_page": printed_p,
                "offset_ok": printed_p == pdf_p + 1 if printed_p is not None else False,
                "block_count": len(page["blocks"]),
                "table_count": sum(1 for b in page["blocks"] if b["kind"] == "table"),
                "char_count": len(full_text),
                "image_path": page.get("image_path", ""),
            }
        )
        if "\ufffd" in full_text:
            replacement_char_pages.append(pdf_p)
        if len(full_text.strip()) < 100:
            low_text_pages.append(pdf_p)
        for sym in symbol_pages:
            if sym in full_text:
                symbol_pages[sym].append(pdf_p)

        for block in page["blocks"]:
            if block["kind"] == "table":
                tables_summary.append(
                    {
                        "table_id": block.get("table_id"),
                        "pdf_page": pdf_p,
                        "printed_page": printed_p,
                        "rows": block.get("rows", 0),
                        "cols": block.get("cols", 0),
                        "engine": block.get("engine", "unknown"),
                        "headers": block.get("headers", []),
                        "empty_cells": block.get("empty_cells", 0),
                    }
                )

    # Check critical tables & Clause 3 pairing
    table_pages = sorted({t["pdf_page"] for t in tables_summary})
    checks = {
        "total_pages_28": len(pages) == 28,
        "all_page_offsets_plus_1": all(p["offset_ok"] for p in page_map),
        "table_count_at_least_6": len(tables_summary) >= 6,
        "degree_matrix_p4_present": any(t["pdf_page"] == 4 and t["rows"] >= 4 and t["cols"] >= 5 for t in tables_summary),
        "assessment_table_p12_present": any(t["pdf_page"] == 12 and t["cols"] >= 5 for t in tables_summary),
        "grading_tables_p15_both_present": sum(1 for t in tables_summary if t["pdf_page"] == 15) >= 2,
        "mu_sigma_preserved_p15": (15 in symbol_pages["μ"]) and (15 in symbol_pages["σ"]),
        "zero_replacement_chars": len(replacement_char_pages) == 0,
        "no_low_text_pages": len(low_text_pages) == 0,
    }

    clause_3_check = None
    if chunks:
        c3 = [c for c in chunks if "Clause 3" in c["text"] and "Copying from any unauthorized" in c["text"]]
        clause_3_check = {
            "found": bool(c3),
            "paired_with_penalty_1000": any("1000" in c["text"] and "Penalty" in c["text"] for c in c3),
            "pages": c3[0]["page_range_label"] if c3 else "",
        }
        checks["clause_3_paired_with_penalty"] = clause_3_check["paired_with_penalty_1000"]

    return {
        "source_pdf": str(pdf_path) if pdf_path else "data/KLH_Document.pdf",
        "total_pdf_pages": len(pages),
        "total_tables_extracted": len(tables_summary),
        "table_pdf_pages": table_pages,
        "tables": tables_summary,
        "symbols_detected_pdf_pages": symbol_pages,
        "replacement_char_pdf_pages": replacement_char_pages,
        "low_text_pdf_pages": low_text_pages,
        "clause_3_continuity_check": clause_3_check,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "page_map": page_map,
        "known_source_inconsistencies": KNOWN_SOURCE_INCONSISTENCIES,
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
