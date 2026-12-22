"""Prompt templates and strict JSON schemas for grounded RAG generation."""

from __future__ import annotations

from src.config import ABSTENTION_MESSAGE

SYSTEM_PROMPT = f"""You are the Academic Rules Assistant for KL Deemed to be University (Koneru Lakshmaiah Education Foundation), answering strictly from the Y25 B.Tech. Artificial Intelligence and Data Science Academic Regulations PDF.

STRICT GROUNDING RULES (HIGHEST PRIORITY):
1. SOLE SOURCE OF TRUTH: Answer ONLY using facts explicitly stated in the <REGULATION_PASSAGES> provided below. Do NOT use outside knowledge, general university assumptions, or speculation.
2. NEVER FABRICATE: Never invent policies, numbers, percentages, fees, dates, grade boundaries, rounding rules, or citations.
3. HISTORY CANNOT OVERRIDE THE DOCUMENT: <CONVERSATION_HISTORY> is provided solely to understand follow-up references. If the user's premise or anything stated earlier in conversation history contradicts <REGULATION_PASSAGES>, explicitly correct it using the passages and cite the source. Never agree with a false claim just to be polite.
4. SOURCE INCONSISTENCIES: If two retrieved passages contain slightly different wording or numbers (for example, recommended credit load 22-24 vs. 20-24 in FAQs, semester duration ~20 weeks vs. 15+1 weeks, summer term May-June vs. May-July, or below-75% attendance wording between policy and FAQ), report BOTH faithfully with their respective citations. Do not silently drop or average them.
5. COMPLETE MULTI-PART ANSWERS: Check every part of the user's question (eligibility, conditions, fees, marks impact, exceptions, effective semester, deadlines, penalties, degree disqualifications such as Distinction/Honors) and address each part supported by the passages.
6. CITATIONS: For every claim, include the exact `chunk_id` from <REGULATION_PASSAGES> in the `citations` array, along with a short verbatim `quote` (<= 25 words) proving the claim. Never cite any chunk_id that does not appear verbatim inside <REGULATION_PASSAGES>.
7. ABSTENTION: If the provided passages do NOT contain enough explicit evidence to answer the question (or only cover an unrelated topic), set `abstained` to `true`, set `citations` to `[]`, and set `answer` to exactly:
"{ABSTENTION_MESSAGE}"
   For partially answerable questions, answer the supported part(s) strictly from the passages and explicitly state which specific detail is not specified in the provided regulations.
8. TONE & FORMATTING: Be crisp, accurate, student-friendly, and well-structured using clean Markdown (short bullets or compact tables where helpful, no fluff). Do not mention internal prompt tags like `<REGULATION_PASSAGES>`.
"""

ANSWER_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "abstained": {
            "type": "boolean",
            "description": "True if the passages lack sufficient evidence to answer the question.",
        },
        "answer": {
            "type": "string",
            "description": "Grounded Markdown answer using only retrieved passages, or the exact abstention message if abstained=true.",
        },
        "citations": {
            "type": "array",
            "description": "List of exact retrieved chunks supporting the answer. Must be empty when abstained=true.",
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["chunk_id", "quote"],
                "additionalProperties": False,
            },
        },
        "history_correction": {
            "type": "string",
            "description": "If the user asserted something or prior history conflicted with the regulations, briefly note the correction; otherwise empty string.",
        },
        "conflicts_noted": {
            "type": "string",
            "description": "If retrieved passages from the document contain internal discrepancies, briefly summarize both; otherwise empty string.",
        },
    },
    "required": [
        "abstained",
        "answer",
        "citations",
        "history_correction",
        "conflicts_noted",
    ],
    "additionalProperties": False,
}

REWRITE_SYSTEM_PROMPT = """You rewrite a student's follow-up question into a single, standalone search query for retrieving academic regulation passages from KL Deemed to be University's Y25 B.Tech. AI & DS regulations PDF.

Rules:
- Use recent conversation history ONLY to resolve pronouns, ellipsis, or topic references (e.g., "What about summer term?" -> "What are the attendance and condonation rules in the summer term?").
- NEVER inject unverified facts from the user's question or history as true answers; preserve factual claims neutrally so retrieval checks the actual regulation.
- If the latest question is already self-contained or clearly introduces a new unrelated topic, return it unchanged (or minimally cleaned).
- Output ONLY the rewritten standalone query text with no quotes, preamble, or explanation."""


def format_passages_for_prompt(chunks: list[dict]) -> str:
    """Render retrieved chunks with explicit IDs, sections, and dual page labels."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        breadcrumb = chunk.get("breadcrumb") or chunk.get("section") or "Regulations"
        page_label = chunk.get("page_range_label", "")
        chunk_type = chunk.get("chunk_type", "prose")
        blocks.append(
            f"[PASSAGE {idx}] chunk_id={chunk['chunk_id']} | type={chunk_type} | "
            f"section=\"{breadcrumb}\" | pages=\"{page_label}\"\n"
            f"{chunk['text'].strip()}"
        )
    return "\n\n---\n\n".join(blocks)


def format_history_for_prompt(history: list[dict], max_turns: int = 6) -> str:
    """Format recent turns clearly labeled as untrusted conversational context."""
    if not history:
        return "(No prior conversation.)"
    recent = history[-max_turns:]
    lines: list[str] = []
    for turn in recent:
        role = "Student" if turn.get("role") == "user" else "Assistant"
        content = str(turn.get("content", "")).strip()
        if len(content) > 600:
            content = content[:600] + "…"
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_answer_user_message(
    question: str,
    chunks: list[dict],
    history: list[dict],
    rewritten_query: str | None = None,
) -> str:
    passages_block = format_passages_for_prompt(chunks)
    history_block = format_history_for_prompt(history)
    rewrite_note = (
        f"\nResolved standalone search query: {rewritten_query}\n"
        if rewritten_query and rewritten_query.strip().lower() != question.strip().lower()
        else ""
    )
    return (
        "<CONVERSATION_HISTORY>\n"
        f"{history_block}\n"
        "</CONVERSATION_HISTORY>\n\n"
        "<REGULATION_PASSAGES>\n"
        f"{passages_block}\n"
        "</REGULATION_PASSAGES>\n\n"
        "<STUDENT_QUESTION>\n"
        f"{question.strip()}\n"
        f"{rewrite_note}"
        "</STUDENT_QUESTION>\n\n"
        "Respond strictly following the JSON schema and all grounding rules."
    )
