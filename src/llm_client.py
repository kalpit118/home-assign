"""Provider-agnostic LLM client (Gemini default + OpenAI-compatible option) with backoff."""

from __future__ import annotations

from dataclasses import dataclass
import os
import random
import time
from typing import Any, Protocol

from dotenv import load_dotenv
import httpx

from src.privacy import sanitize_log_message
from src.schema import EVENT_TYPES, PERSON_TYPES, STATUS_TYPES

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "required": ["call_id", "client_id", "events"],
    "properties": {
        "call_id": {"type": "STRING"},
        "client_id": {"type": "STRING"},
        "events": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "required": [
                    "event_type",
                    "person",
                    "status",
                    "event_date",
                    "evidence_turns",
                    "evidence_quote",
                    "needs_review",
                ],
                "properties": {
                    "event_type": {"type": "STRING", "enum": list(EVENT_TYPES)},
                    "person": {"type": "STRING", "enum": list(PERSON_TYPES)},
                    "status": {"type": "STRING", "enum": list(STATUS_TYPES)},
                    "event_date": {"type": "STRING", "nullable": True},
                    "evidence_turns": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                    },
                    "evidence_quote": {"type": "STRING"},
                    "needs_review": {"type": "BOOLEAN"},
                },
            },
        },
    },
}


@dataclass
class LLMResponse:
    """Raw completion text and operational telemetry."""

    text: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    retries: int = 0


class LLMClient(Protocol):
    """Minimal interface allowing dependency injection in unit tests."""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a completion for the given prompts."""
        ...


class LLMError(RuntimeError):
    """Raised when an LLM request fails permanently after retries."""


def _backoff_seconds(attempt: int, retry_after: str | None = None) -> float:
    if retry_after:
        try:
            parsed = float(retry_after)
            if parsed > 0:
                return min(parsed, 30.0)
        except ValueError:
            pass
    base = min(2.0**attempt, 20.0)
    return base + random.uniform(0.1, 0.7)


class GeminiClient:
    """Google AI Studio Gemini REST client using header-based auth and JSON schema."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        use_response_schema: bool = True,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and set GEMINI_API_KEY."
            )
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.use_response_schema = use_response_schema
        self._client = httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        self._client.close()

    def _build_body(
        self, system_prompt: str, user_prompt: str, include_schema: bool
    ) -> dict[str, Any]:
        generation_config: dict[str, Any] = {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        }
        if include_schema:
            generation_config["responseSchema"] = GEMINI_RESPONSE_SCHEMA
        return {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        include_schema = self.use_response_schema
        retries = 0
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            body = self._build_body(system_prompt, user_prompt, include_schema)
            try:
                response = self._client.post(url, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(_backoff_seconds(attempt))
                    continue
                raise LLMError(
                    f"Gemini transport failure: {sanitize_log_message(type(exc).__name__)}"
                ) from exc

            if response.status_code == 400 and include_schema:
                # Fallback cleanly if a custom Gemini model rejects strict responseSchema.
                include_schema = False
                continue

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(
                        _backoff_seconds(attempt, response.headers.get("Retry-After"))
                    )
                    continue
                raise LLMError(
                    f"Gemini HTTP {response.status_code} after {retries} retries"
                )

            if response.status_code >= 400:
                detail = ""
                try:
                    err_msg = response.json().get("error", {}).get("message", "")
                    if err_msg:
                        detail = f": {sanitize_log_message(err_msg[:220])}"
                except Exception:
                    pass
                raise LLMError(f"Gemini HTTP {response.status_code}{detail}")

            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise LLMError("Gemini returned no candidates")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise LLMError("Gemini returned empty text")

            usage = data.get("usageMetadata") or {}
            latency_ms = (time.perf_counter() - start) * 1000.0
            return LLMResponse(
                text=text,
                prompt_tokens=int(usage.get("promptTokenCount") or 0),
                output_tokens=int(usage.get("candidatesTokenCount") or 0),
                latency_ms=latency_ms,
                retries=retries,
            )

        raise LLMError("Gemini request exhausted retries")


class OpenAICompatibleClient:
    """Fallback OpenAI-compatible chat completions client (OpenAI / Groq / OpenRouter)."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout_seconds: float = 45.0,
        max_retries: int = 3,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing.")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self._client = httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        self._client.close()

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        retries = 0
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(url, headers=headers, json=body)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(_backoff_seconds(attempt))
                    continue
                raise LLMError(
                    f"OpenAI-compatible transport failure: {type(exc).__name__}"
                ) from exc

            if response.status_code in _RETRYABLE_STATUS_CODES:
                if attempt < self.max_retries:
                    retries += 1
                    time.sleep(
                        _backoff_seconds(attempt, response.headers.get("Retry-After"))
                    )
                    continue
                raise LLMError(
                    f"LLM HTTP {response.status_code} after {retries} retries"
                )

            if response.status_code >= 400:
                raise LLMError(f"LLM HTTP {response.status_code}")

            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise LLMError("LLM returned no choices")
            text = (choices[0].get("message", {}).get("content") or "").strip()
            if not text:
                raise LLMError("LLM returned empty content")

            usage = data.get("usage") or {}
            latency_ms = (time.perf_counter() - start) * 1000.0
            return LLMResponse(
                text=text,
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                latency_ms=latency_ms,
                retries=retries,
            )

        raise LLMError("LLM request exhausted retries")


def create_llm_client(
    provider: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """Create configured LLM client from .env and environment variables."""
    load_dotenv(override=False)
    selected_provider = (provider or os.getenv("LLM_PROVIDER") or "gemini").strip().lower()

    if selected_provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        selected_model = model or os.getenv("LLM_MODEL") or "gemini-3.5-flash-lite"
        return GeminiClient(api_key=api_key, model=selected_model)

    if selected_provider in {"openai", "groq", "openrouter"}:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY") or ""
        base_url = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        selected_model = model or os.getenv("LLM_MODEL") or "gpt-4o-mini"
        return OpenAICompatibleClient(
            api_key=api_key, model=selected_model, base_url=base_url
        )

    raise ValueError(f"Unsupported LLM_PROVIDER: {selected_provider!r}")
