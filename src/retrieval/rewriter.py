"""Follow-up query rewriter that resolves references without overriding document authority."""

from __future__ import annotations

import logging
import re

from src.llm.groq_client import GroqClient
from src.llm.prompts import REWRITE_SYSTEM_PROMPT, format_history_for_prompt

logger = logging.getLogger(__name__)

FOLLOWUP_HINT_RE = re.compile(
    r"\b(it|its|that|this|those|these|they|them|their|he|she|same|above|previous|"
    r"instead|also|too|what about|how about|and if|in that case|does that|is that|"
    r"apply|exempt|still|earlier|you said|confirm|summer instead|there)\b",
    re.I,
)


def needs_rewrite(question: str, history: list[dict]) -> bool:
    if not history:
        return False
    q = question.strip()
    # Only rewrite when the message actually contains a follow-up cue or pronoun.
    # Avoids corrupting short standalone queries (e.g. "what is peo3?", "tell me about po5")
    # with unrelated prior conversation history, and saves Groq TPM quota.
    return bool(FOLLOWUP_HINT_RE.search(q))


def rewrite_followup(
    question: str,
    history: list[dict],
    groq_client: GroqClient | None,
) -> tuple[str, bool]:
    """Return (standalone_query, was_rewritten)."""
    if not needs_rewrite(question, history) or groq_client is None or not groq_client.is_configured:
        return question.strip(), False

    user_msg = (
        f"<CONVERSATION_HISTORY>\n{format_history_for_prompt(history, max_turns=6)}\n</CONVERSATION_HISTORY>\n\n"
        f"Latest student question: {question.strip()}\n\n"
        "Rewrite into a single standalone search query:"
    )
    try:
        rewritten = groq_client.complete_text(
            system_prompt=REWRITE_SYSTEM_PROMPT,
            user_message=user_msg,
            model=groq_client.settings.groq_rewrite_model,
            max_tokens=160,
        )
        cleaned = rewritten.strip().strip('"').strip("'").replace("\n", " ")
        if cleaned and len(cleaned) >= 4 and len(cleaned) <= 320:
            return cleaned, cleaned.lower() != question.strip().lower()
    except Exception as exc:
        logger.warning("Query rewrite failed (%s); using original query.", exc)
    return question.strip(), False
