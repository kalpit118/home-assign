"""Per-call life-event extraction with malformed-output recovery, repair, and privacy guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from pydantic import ValidationError

from src.llm_client import LLMClient, LLMError
from src.privacy import (
    PrivacyStats,
    find_sensitive_leaks,
    sanitize_call_turns,
    sanitize_log_message,
    sanitize_output_quote,
)
from src.prompts import SYSTEM_PROMPT, build_extraction_prompt, build_repair_prompt
from src.schema import (
    CallPrediction,
    LifeEvent,
    TranscriptCall,
    validate_prediction_against_call,
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


@dataclass
class BatchTelemetry:
    """Operational metrics aggregated across a pipeline batch (contains zero PII)."""

    calls_processed: int = 0
    events_extracted: int = 0
    repair_attempts: int = 0
    repair_successes: int = 0
    validation_fallbacks: int = 0
    llm_failures: int = 0
    llm_retries: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_latency_ms: float = 0.0
    privacy: PrivacyStats = field(default_factory=PrivacyStats)
    warnings: list[str] = field(default_factory=list)


def extract_json_payload(raw_text: str) -> Any:
    """Parse JSON from a model response, stripping code fences and trailing commas."""
    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    candidates = [text]
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidates.append(text[first_bracket : last_bracket + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        for attempt_text in (candidate, _TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                return json.loads(attempt_text)
            except json.JSONDecodeError as exc:
                last_error = exc

    raise ValueError(f"Response is not valid JSON: {last_error}")


def _coerce_prediction_dict(raw_data: Any, call: TranscriptCall) -> dict[str, Any]:
    """Normalize common structural variations before strict Pydantic validation."""
    if isinstance(raw_data, list):
        return {
            "call_id": call.call_id,
            "client_id": call.client_id,
            "events": raw_data,
        }
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected JSON object or list, got {type(raw_data).__name__}")

    normalized = dict(raw_data)
    normalized.setdefault("call_id", call.call_id)
    normalized.setdefault("client_id", call.client_id)
    if normalized.get("events") is None:
        normalized["events"] = []
    return normalized


def _apply_privacy_postfilter(
    prediction: CallPrediction,
    privacy_stats: PrivacyStats,
) -> tuple[CallPrediction, list[str]]:
    """Strip disallowed PII/health text from quotes and detect non-recoverable leaks."""
    clean_events: list[LifeEvent] = []
    errors: list[str] = []

    for idx, event in enumerate(prediction.events):
        cleaned_quote, was_modified = sanitize_output_quote(event.evidence_quote)
        if not cleaned_quote:
            privacy_stats.events_dropped_sensitive += 1
            errors.append(
                f"events[{idx}].evidence_quote contained only disallowed health or PII text"
            )
            continue

        leaks = find_sensitive_leaks(cleaned_quote)
        if leaks:
            privacy_stats.events_dropped_sensitive += 1
            errors.append(
                f"events[{idx}].evidence_quote still flagged for {', '.join(leaks)}"
            )
            continue

        if was_modified:
            privacy_stats.output_quotes_sanitized += 1
            clean_events.append(
                event.model_copy(
                    update={"evidence_quote": cleaned_quote, "needs_review": True}
                )
            )
        else:
            clean_events.append(event)

    return prediction.model_copy(update={"events": clean_events}), errors


def _parse_and_validate(
    raw_reply: str,
    sanitized_call: TranscriptCall,
    raw_call: TranscriptCall,
    privacy_stats: PrivacyStats,
) -> tuple[CallPrediction | None, list[str]]:
    """Parse raw model text, validate schema + turn grounding, and enforce privacy."""
    try:
        parsed = extract_json_payload(raw_reply)
        coerced = _coerce_prediction_dict(parsed, sanitized_call)
        prediction = CallPrediction.model_validate(coerced)
    except (ValueError, ValidationError) as exc:
        return None, [sanitize_log_message(str(exc))]

    prediction, privacy_errors = _apply_privacy_postfilter(prediction, privacy_stats)
    semantic_errors = validate_prediction_against_call(
        prediction, sanitized_call, raw_call
    )
    all_errors = privacy_errors + semantic_errors
    if all_errors:
        return None, all_errors
    return prediction, []


def extract_call(
    call: TranscriptCall,
    llm_client: LLMClient,
    telemetry: BatchTelemetry | None = None,
    max_repairs: int = 2,
) -> CallPrediction:
    """Extract and validate life events for one transcript call with repair fallback."""
    stats = telemetry or BatchTelemetry()
    stats.calls_processed += 1

    sanitized_call, redactions = sanitize_call_turns(call)
    stats.privacy.pii_masked_in_inputs += redactions

    prompt = build_extraction_prompt(sanitized_call)
    raw_reply = ""
    errors: list[str] = []

    for attempt in range(max_repairs + 1):
        try:
            response = llm_client.generate(SYSTEM_PROMPT, prompt)
        except LLMError as exc:
            stats.validation_fallbacks += 1
            stats.llm_failures += 1
            stats.warnings.append(
                f"{call.call_id}: LLM failure ({sanitize_log_message(str(exc))})"
            )
            return CallPrediction(
                call_id=call.call_id, client_id=call.client_id, events=[]
            )

        stats.llm_retries += response.retries
        stats.prompt_tokens += response.prompt_tokens
        stats.output_tokens += response.output_tokens
        stats.total_latency_ms += response.latency_ms
        raw_reply = response.text

        attempt_privacy = PrivacyStats()
        prediction, errors = _parse_and_validate(
            raw_reply, sanitized_call, call, attempt_privacy
        )
        if prediction is not None:
            stats.privacy.output_quotes_sanitized += (
                attempt_privacy.output_quotes_sanitized
            )
            stats.privacy.events_dropped_sensitive += (
                attempt_privacy.events_dropped_sensitive
            )
            if attempt > 0:
                stats.repair_successes += 1
            stats.events_extracted += len(prediction.events)
            return prediction

        if attempt < max_repairs:
            stats.repair_attempts += 1
            prompt = build_repair_prompt(sanitized_call, raw_reply, errors)

    stats.privacy.events_dropped_sensitive += attempt_privacy.events_dropped_sensitive

    stats.validation_fallbacks += 1
    stats.warnings.append(
        f"{call.call_id}: validation failed after {max_repairs} repairs ({len(errors)} error(s))"
    )
    return CallPrediction(call_id=call.call_id, client_id=call.client_id, events=[])


def extract_batch(
    calls: list[TranscriptCall],
    llm_client: LLMClient,
    max_repairs: int = 2,
) -> tuple[list[CallPrediction], BatchTelemetry]:
    """Process all calls in sequence, isolating per-call failures cleanly."""
    telemetry = BatchTelemetry()
    predictions = [
        extract_call(call, llm_client, telemetry=telemetry, max_repairs=max_repairs)
        for call in calls
    ]
    return predictions, telemetry
