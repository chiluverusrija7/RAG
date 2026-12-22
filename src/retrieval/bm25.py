"""BM25 sparse retrieval with domain-aware tokenization for academic regulations."""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

# Preserves percentages (72%, 85%), decimals (7.75, 6.75), hyphenated codes (L-T-P-S, 0-0-X-X),
# grades with signs (A+, B+), Greek letters (μ, σ), and alphanumeric words (PO1, CO1, DT).
TOKEN_PATTERN = re.compile(
    r"(?:\d+(?:\.\d+)?%)"
    r"|(?:\d+(?:\.\d+)?)"
    r"|(?:[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+)"
    r"|(?:[A-Za-z]\+)"
    r"|(?:[μσ≥≤])"
    r"|(?:[A-Za-z]+)",
    re.UNICODE,
)

STOPWORDS = frozenset(
    {
        "the", "is", "are", "was", "were", "be", "been", "being", "a", "an",
        "and", "or", "of", "to", "in", "for", "on", "with", "at", "by", "from",
        "as", "that", "this", "these", "those", "it", "its", "into", "what",
        "which", "who", "whom", "how", "when", "where", "why", "can", "could",
        "would", "should", "will", "do", "does", "did", "have", "has", "had",
        "my", "me", "i", "we", "our", "you", "your", "their", "there", "also",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize regulation text while preserving numeric thresholds, codes, and symbols."""
    if not text:
        return []
    tokens: list[str] = []
    for match in TOKEN_PATTERN.findall(text):
        tok = match.lower()
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        # Also index bare digits for percentage tokens so "72" matches "72%" and vice versa.
        if tok.endswith("%"):
            tokens.append(tok[:-1])
        # Split hyphenated tokens (e.g. "l-t-p-s" -> also "ltps", "first-attempt").
        if "-" in tok:
            parts = [p for p in tok.split("-") if p and p not in STOPWORDS]
            tokens.extend(parts)
            joined = "".join(tok.split("-"))
            if len(joined) >= 2:
                tokens.append(joined)
    return tokens


class BM25Retriever:
    """Lightweight persistent BM25 index over chunk dictionaries."""

    def __init__(self, chunk_ids: list[str], corpus_tokens: list[list[str]]) -> None:
        self.chunk_ids = chunk_ids
        self.corpus_tokens = corpus_tokens
        self.bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None

    @classmethod
    def build(cls, chunks: list[dict[str, Any]]) -> "BM25Retriever":
        chunk_ids = [c["chunk_id"] for c in chunks]
        corpus_tokens = [
            tokenize(f"{c.get('section', '')} {c.get('subsection', '')} {c.get('text', '')}")
            for c in chunks
        ]
        return cls(chunk_ids=chunk_ids, corpus_tokens=corpus_tokens)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"chunk_ids": self.chunk_ids, "corpus_tokens": self.corpus_tokens}, fh)

    @classmethod
    def load(cls, path: Path) -> "BM25Retriever":
        with path.open("rb") as fh:
            payload = pickle.load(fh)
        return cls(chunk_ids=payload["chunk_ids"], corpus_tokens=payload["corpus_tokens"])

    def search(self, query: str, top_k: int = 15) -> list[tuple[str, float]]:
        """Return list of (chunk_id, bm25_score) sorted descending."""
        if not self.bm25 or not self.chunk_ids:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            (self.chunk_ids[idx], float(score))
            for idx, score in ranked[:top_k]
            if score > 0.0
        ]
