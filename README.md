# Academic Rules Assistant — KL Deemed to be University

Grounded RAG assistant for **Y25 B.Tech. Artificial Intelligence and Data Science** academic regulations (`data/KLH_Document.pdf`, Printed pp. 2–29 / PDF pp. 1–28).

> **Strict Single-Source Rule:** Only `data/KLH_Document.pdf` is indexed. `specs/Problem_Statement.pdf` is used exclusively as a requirements and evaluation reference.

## Current MVP Architecture (Zero-Blocker, Fast Startup)

```text
User selects one of 10 official questions or types a query
  → Warm Ivory & Deep Plum Web UI (static/index.html, styles.css, app.js)
  → FastAPI backend (src/api/main.py, src/api/routes.py)
  → Instant BM25 retrieval (121 section-aware chunks, 6 recovered tables, UK↔US spelling normalization)
  → Groq LLM (openai/gpt-oss-120b, fallback llama-3.1-8b-instant) when GROQ_API_KEY is set
      OR transparently labeled live BM25 Extractive Fallback when key is missing/unavailable
  → Deterministic citation verification + exact Printed/PDF page references & PNG previews
```

*(Optional upgrade: set `RETRIEVAL_MODE=hybrid` in `.env` and run `python -m src.ingest.build_index` to enable ChromaDB + ONNX `BAAI/bge-small-en-v1.5` hybrid RRF retrieval.)*

## Setup & Run (Windows PowerShell)

```powershell
# 1. Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure your Groq API key (NO restart needed after editing!)
#    Open E:\RAG\.env and replace PASTE_YOUR_GROQ_API_KEY_HERE with your key from https://console.groq.com/keys

# 3. Start the server (already running on http://127.0.0.1:8000 if launched by assistant)
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Index readiness, chunk count, retrieval mode, Groq config status |
| `GET` | `/api/official-questions` | Exact 10 official test questions from `Problem_Statement.pdf` p. 3 |
| `POST` | `/api/ask` (alias `/api/chat`) | Grounded answer + verified citations + retrieval debug (`mode`: `groq-live` \| `bm25-extractive-fallback` \| `abstention-gate`) |
| `GET` | `/api/pages/{1..28}` | Rendered 150-DPI PNG preview of `KLH_Document.pdf` page |
| `GET` | `/api/audit` | Complete extraction & integrity audit report (6 tables, `μ`/`σ`, page offsets, source inconsistencies) |

## Verification Commands

```powershell
# Extraction, table recovery, symbol preservation, and citation-verifier tests
.\.venv\Scripts\python.exe -m pytest tests/test_extraction.py tests/test_grounding.py -v

# Re-run PDF extraction, audit, and BM25 index rebuild
.\.venv\Scripts\python.exe -m src.ingest.build_index --no-vectors
```

## Supplying Source PDFs Securely (Not Redistributed in Git)

Original university PDFs (`data/KLH_Document.pdf` and `specs/Problem_Statement.pdf`) and full-page PNG renders (`data/processed/page_images/`, `data/processed/extracted_images/`) are **excluded from Git** via `.gitignore` so restricted institutional material is not publicly redistributed.

- The repository **includes** the derived runtime artifacts needed for immediate startup (`data/processed/chunks.json`, `data/processed/klh_structured.json`, `data/processed/extraction_audit.json`, `data/processed/image_table_transcriptions.json`, and `data/bm25_index.pkl`).
- To regenerate PNG page previews locally or re-run extraction, place your authorized copy at `data/KLH_Document.pdf` and run:
  ```powershell
  .\.venv\Scripts\python.exe -m src.ingest.build_index --no-vectors
  ```

## Render Deployment

This repo includes `render.yaml`, `requirements-render.txt`, and `Procfile` for one-click deployment on Render:

1. Connect `https://github.com/chiluverusrija7/RAG` as a new **Blueprint** (or **Web Service**) on Render.
2. Render installs `requirements-render.txt` (lightweight BM25 + FastAPI + Groq, no PyTorch) and starts `uvicorn src.api.main:app --host 0.0.0.0 --port $PORT`.
3. Add **`GROQ_API_KEY`** under **Environment Variables** in the Render dashboard (never commit `.env`).
4. Optional: mount a persistent disk or supply `KLH_Document.pdf` securely to generate PNG previews on `/api/pages/{1..28}`.

## Security Notes

- `.env` is listed in `.gitignore` and never committed.
- `GROQ_API_KEY` is read strictly on the backend — never logged, never returned in API responses, and never exposed to frontend JavaScript.
- If `GROQ_API_KEY` is still a placeholder or invalid/rate-limited, the app safely falls back to **verbatim BM25-retrieved PDF passages**, explicitly labeled **`BM25 Extractive Fallback`** (never falsely presented as Groq-generated).
