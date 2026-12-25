"""Privacy guardrails: pre-LLM PII scrubbing and post-LLM health/PII output filtering."""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.schema import TranscriptCall, Turn

# Indian PAN (e.g. ABCDE1234F)
_PAN_RE = re.compile(r"\b[A-Za-z]{5}[0-9]{4}[A-Za-z]\b")
# Aadhaar / 12-digit ID numbers
_AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
# Labeled ID numbers (passport, voter ID, Aadhaar, PAN, driving license) - requires >=1 digit so words like "PAN confirm" aren't masked
_LABELED_ID_RE = re.compile(
    r"(\b(?:pan|aadhaa?r|passport|voter\s*id|driving\s*licen[cs]e|dl)\s*(?:no\.?|number|id)?\s*[:#-]?\s*)(?=[A-Za-z0-9-]*\d)([A-Za-z0-9-]{6,20})\b",
    re.IGNORECASE,
)
# Phone numbers (Indian 10-digit mobiles like 90000 00000 / +91 9876543210 and 3-3-4 formats)
_PHONE_RE = re.compile(
    r"(?:\+?91[\s-]?)?\b[6-9]\d{4}[\s-]?\d{5}\b|\b\d{3}[\s-]\d{3}[\s-]\d{4}\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Health / medical procedure or diagnosis terms (avoids stripping "medical college" / "doctor" education plans)
_HEALTH_TERMS = (
    "surgery",
    "bypass",
    "angioplasty",
    "stent",
    "hospital",
    "hospitalised",
    "hospitalized",
    "icu",
    "diagnosis",
    "diagnosed",
    "cancer",
    "tumor",
    "tumour",
    "diabetes",
    "diabetic",
    "dialysis",
    "chemo",
    "chemotherapy",
    "brain stroke",
    "heart stroke",
    "paralysis",
    "heart attack",
    "cardiac",
    "fracture",
    "illness",
    "disease",
    "treatment",
    "operation",
    "operated",
    "admitted",
    "biopsy",
    "prescription",
    "bharti",
    "bimari",
    "bimaar",
    "ilaaj",
    "ilaj",
    "dawai",
    "dava",
    "tabiyat",
)
_HEALTH_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _HEALTH_TERMS) + r")\b",
    re.IGNORECASE,
)

# Sentence/clause boundary splitter preserving text cleanliness
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+|\s*(?:\.\.\.|…|\n|\|)\s*")


@dataclass
class PrivacyStats:
    """Counts of deterministic privacy interventions without storing raw values."""

    pii_masked_in_inputs: int = 0
    output_quotes_sanitized: int = 0
    events_dropped_sensitive: int = 0


def redact_pii(text: str) -> tuple[str, int]:
    """Replace phone numbers, ID numbers (PAN/Aadhaar/labeled IDs), and emails with placeholders."""
    count = 0

    def _sub(pattern: re.Pattern[str], repl: str, value: str) -> str:
        nonlocal count
        updated, hits = pattern.subn(repl, value)
        count += hits
        return updated

    def _sub_labeled_id(match: re.Match[str]) -> str:
        return f"{match.group(1)}[REDACTED_ID]"

    cleaned = text
    cleaned = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", cleaned)
    cleaned = _sub(_PAN_RE, "[REDACTED_ID]", cleaned)
    cleaned = _sub(_AADHAAR_RE, "[REDACTED_ID]", cleaned)
    cleaned = _sub(_PHONE_RE, "[REDACTED_PHONE]", cleaned)
    cleaned, labeled_hits = _LABELED_ID_RE.subn(_sub_labeled_id, cleaned)
    count += labeled_hits
    return cleaned, count


def contains_health_info(text: str) -> bool:
    """Return True if text mentions medical conditions, procedures, or hospitalization."""
    return bool(_HEALTH_RE.search(text))


def contains_pii(text: str) -> bool:
    """Return True if raw unredacted PII patterns remain in text."""
    return any(
        pattern.search(text)
        for pattern in (_EMAIL_RE, _PAN_RE, _AADHAAR_RE, _PHONE_RE)
    )


def find_sensitive_leaks(text: str) -> list[str]:
    """Detect any PII or health-info categories present in text without returning raw data."""
    leaks: list[str] = []
    if _PAN_RE.search(text) or _AADHAAR_RE.search(text):
        leaks.append("id_number")
    if _PHONE_RE.search(text):
        leaks.append("phone_number")
    if _EMAIL_RE.search(text):
        leaks.append("email")
    if _HEALTH_RE.search(text):
        leaks.append("health_info")
    return leaks


def sanitize_call_turns(call: TranscriptCall) -> tuple[TranscriptCall, int]:
    """Return a copy of TranscriptCall with PII masked in all turns."""
    total_redactions = 0
    sanitized_turns: list[Turn] = []
    for turn in call.turns:
        cleaned_text, hits = redact_pii(turn.text)
        total_redactions += hits
        sanitized_turns.append(
            Turn(turn=turn.turn, speaker=turn.speaker, text=cleaned_text)
        )
    sanitized_call = TranscriptCall(
        call_id=call.call_id,
        client_id=call.client_id,
        call_date=call.call_date,
        turns=sanitized_turns,
    )
    return sanitized_call, total_redactions


def sanitize_output_quote(quote: str) -> tuple[str, bool]:
    """Strip any PII or health clauses from an extracted quote.

    Returns (cleaned_quote, was_modified). If every clause contained disallowed
    sensitive data, cleaned_quote is empty so the caller can repair or drop the event.
    """
    redacted, pii_hits = redact_pii(quote)
    modified = pii_hits > 0 or "[REDACTED_" in redacted

    clauses = [c.strip() for c in _SENTENCE_SPLIT_RE.split(redacted) if c.strip()]
    clean_clauses: list[str] = []
    for clause in clauses:
        if contains_health_info(clause) or "[REDACTED_" in clause:
            modified = True
            continue
        clean_clauses.append(clause)

    cleaned = " ".join(clean_clauses).strip()
    return cleaned, modified


def sanitize_log_message(message: str) -> str:
    """Scrub PII and health references before emitting any message to logs or stderr."""
    cleaned, _ = redact_pii(message)
    cleaned = _HEALTH_RE.sub("[REDACTED_HEALTH]", cleaned)
    return cleaned
