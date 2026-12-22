# Architecture Note — KLH Academic Rules Assistant

**Source Scope:** Exclusively `data/KLH_Document.pdf` (28 PDF pages; Printed headers pp. 2–29, offset `+1`). `specs/Problem_Statement.pdf` is never indexed.

## 1. PDF Extraction & Section-Aware Chunking

- **Hybrid Extraction (`src/ingest/extract.py`):** PyMuPDF provides font/color hierarchy (purple H1, orange H2, bold H3), reading-order text, Symbol/Greek glyph restoration (`μ`, `σ`, `≥`, `≤`), and 150-DPI PNG page previews. `pdfplumber` (with PyMuPDF fallback) extracts all **6 structured tables** (PEOs, PO/PSO, 5×6 Degree Combination Matrix on Printed p. 5, merged-header Assessment Weightage table on Printed p. 13, and both Absolute & Relative Grading tables on Printed p. 16) as Markdown, suppressing duplicate raw text inside table bounding boxes. Running headers/footers and PDF soft-hyphen `\ufffd` artifacts are cleaned deterministically without modifying factual content or original source inconsistencies.
- **Cross-Page Logical Chunking (`src/ingest/chunker.py`):** Pages are stitched into one continuous stream before chunking so cross-page policies stay intact (e.g., `Branch Transfer` across pp. 10–11, `Malpractice Clause 3` paired with its `Penalty: Rs. 1000` across pp. 21–22, `Supplementary` across pp. 17–18).
  - **Tables:** Kept atomic; Relative/Absolute grading tables retain the `≥25 students` rule and `μ`/`σ` definitions.
  - **Structured items:** Malpractice clauses (`1–8`) and FAQ Q&As are atomic; Glossary definitions group 2–4 entries (~240 words max).
  - **Prose:** Max ~360 words with ~65-word overlap strictly within the same section.
  - Every chunk embeds with a breadcrumb header (`[Section > Subsection | Printed p. X (PDF p. Y)]`).

## 2. Hybrid Retrieval & Abstention Gate

- **Dense Vector Search:** `BAAI/bge-small-en-v1.5` (cosine similarity, BGE query instruction prefix) stored in persistent **ChromaDB**.
- **Sparse Lexical Search:** `BM25Okapi` with custom tokenization preserving percentages (`72%`, `85%`), decimals (`7.75`, `6.75`), hyphenated codes (`L-T-P-S`, `0-0-X-X`), grades (`A+`, `B+`), and Greek symbols (`μ`, `σ`).
- **Fusion & Reranking:** Weighted Reciprocal Rank Fusion (`0.55` dense + `0.45` BM25, `k = 60`), pulling top-15 from each retriever, optionally reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` to the final top-8 chunks.
- **Pre-LLM Abstention Gate:** Queries failing calibrated similarity / reranker thresholds immediately return the standard abstention statement without risking LLM hallucination.

## 3. Grounded Prompting, Follow-Ups & Citation Verification

- **Model Stack:** Configured via `.env` using currently supported Groq production models (`openai/gpt-oss-120b` primary with `reasoning_effort=low`, `include_reasoning=false`, `strict: true` JSON schema; `openai/gpt-oss-20b` for follow-up query rewriting; `llama-3.1-8b-instant` fallback).
- **Anti-Override Follow-Up Design:** Conversation history is used *only* to rewrite anaphoric follow-ups into standalone search queries. During generation, `<CONVERSATION_HISTORY>` is explicitly subordinate to `<REGULATION_PASSAGES>` — if a user premise or prior assistant message conflicts with the PDF, the model corrects it using the passages.
- **Faithful Inconsistency Handling:** Internal discrepancies in `KLH_Document.pdf` (e.g., `22–24` vs. `20–24` recommended credits, `~20 weeks` vs. `15+1 weeks` semester, `May–June` vs. `May–July` summer term, `<75%` condonation board vs. FAQ detention wording) are reported with both citations rather than silently overwritten.
- **Deterministic Verifier (`src/llm/verifier.py`):** Every returned `chunk_id` is checked against the exact retrieved candidate set; invalid/hallucinated IDs are dropped, and zero valid citations force abstention. All section labels, Printed/PDF page ranges, and preview PNG links are populated exclusively from verified index metadata.
