"""Groq API client with structured outputs, retries, timeouts, and model fallback."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    Groq,
    RateLimitError,
)

from src.config import Settings, get_settings
from src.llm.prompts import ANSWER_JSON_SCHEMA

logger = logging.getLogger(__name__)


class GroqServiceError(RuntimeError):
    """Raised when Groq generation cannot complete."""


class GroqClient:
    """Thin resilient wrapper around the official Groq Python SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: Groq | None = None
        if self.settings.has_groq_key:
            self._client = Groq(
                api_key=self.settings.groq_api_key,
                timeout=self.settings.groq_timeout_seconds,
                max_retries=0,  # Managed explicitly for fallback & logging
            )

    @property
    def is_configured(self) -> bool:
        return self._client is not None

    def _is_reasoning_model(self, model_name: str) -> bool:
        low = model_name.lower()
        return "gpt-oss" in low or "qwen3" in low or "deepseek-r1" in low

    def _build_kwargs(
        self,
        model: str,
        system_prompt: str,
        user_message: str,
        max_tokens: int,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_completion_tokens": max_tokens,
            "temperature": 0.0,
        }
        if self._is_reasoning_model(model):
            effort = self.settings.groq_reasoning_effort
            if effort not in {"low", "medium", "high"}:
                effort = "low"
            kwargs["reasoning_effort"] = effort
            kwargs["include_reasoning"] = False
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "rag_grounded_answer",
                    "strict": True,
                    "schema": json_schema,
                },
            }
        return kwargs

    def _call_with_retry(self, kwargs: dict[str, Any], allow_json_downgrade: bool = True) -> str:
        assert self._client is not None
        last_err: Exception | None = None
        for attempt in range(self.settings.groq_max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content
                return content or ""
            except BadRequestError as exc:
                msg = str(exc).lower()
                # Some fallback models don't support strict json_schema or include_reasoning
                if "include_reasoning" in msg or "reasoning_effort" in msg:
                    kwargs = {k: v for k, v in kwargs.items() if k not in {"include_reasoning", "reasoning_effort"}}
                    last_err = exc
                    continue
                if allow_json_downgrade and "response_format" in kwargs and "json_schema" in msg:
                    kwargs = dict(kwargs)
                    kwargs["response_format"] = {"type": "json_object"}
                    allow_json_downgrade = False
                    last_err = exc
                    continue
                raise GroqServiceError(f"Groq rejected request: {exc}") from exc
            except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
                last_err = exc
                if attempt < self.settings.groq_max_retries:
                    delay = 1.5 * (2**attempt)
                    logger.warning("Groq transient error (%s); retrying in %.1fs", type(exc).__name__, delay)
                    time.sleep(delay)
                    continue
            except APIStatusError as exc:
                last_err = exc
                if exc.status_code >= 500 and attempt < self.settings.groq_max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                break
        raise GroqServiceError(f"Groq API call failed after retries: {last_err}") from last_err

    def complete_text(
        self,
        system_prompt: str,
        user_message: str,
        model: str | None = None,
        max_tokens: int = 256,
    ) -> str:
        if not self._client:
            raise GroqServiceError("GROQ_API_KEY is not configured in .env.")
        target = model or self.settings.groq_model
        kwargs = self._build_kwargs(target, system_prompt, user_message, max_tokens=max_tokens)
        return self._call_with_retry(kwargs, allow_json_downgrade=False)

    def generate_structured_answer(
        self,
        system_prompt: str,
        user_message: str,
        max_tokens: int = 1800,
    ) -> tuple[dict[str, Any], str]:
        """Return (parsed_json_dict, model_used)."""
        if not self._client:
            raise GroqServiceError(
                "GROQ_API_KEY is not configured. Copy .env.example to .env and add your Groq API key."
            )

        models_to_try = [self.settings.groq_model]
        fb = self.settings.groq_fallback_model
        if fb and fb not in models_to_try:
            models_to_try.append(fb)

        last_err: Exception | None = None
        for model_name in models_to_try:
            try:
                kwargs = self._build_kwargs(
                    model=model_name,
                    system_prompt=system_prompt,
                    user_message=user_message,
                    max_tokens=max_tokens,
                    json_schema=ANSWER_JSON_SCHEMA,
                )
                raw = self._call_with_retry(kwargs, allow_json_downgrade=True)
                parsed = _parse_json_safely(raw)
                return parsed, model_name
            except Exception as exc:
                last_err = exc
                logger.warning("Model %s failed (%s); trying fallback if available.", model_name, exc)
                continue

        raise GroqServiceError(f"All configured Groq models failed: {last_err}") from last_err


def _parse_json_safely(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise ValueError(f"Could not parse JSON from Groq output: {text[:250]}")
