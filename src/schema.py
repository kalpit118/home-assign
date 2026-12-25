"""Strict Pydantic schemas and semantic validators for transcript inputs and event predictions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

EVENT_TYPES = (
    "wedding",
    "child_education",
    "birth",
    "home_purchase",
    "job_change",
    "retirement",
)
PERSON_TYPES = ("self", "spouse", "son", "daughter", "parent", "grandchild")
STATUS_TYPES = ("planned", "tentative", "completed", "cancelled")

EventType = Literal[
    "wedding",
    "child_education",
    "birth",
    "home_purchase",
    "job_change",
    "retirement",
]
PersonType = Literal["self", "spouse", "son", "daughter", "parent", "grandchild"]
StatusType = Literal["planned", "tentative", "completed", "cancelled"]

_CALL_DATE_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$")
_EVENT_DATE_RE = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]))?$")
_WS_RE = re.compile(r"\s+")


class Turn(BaseModel):
    """Single numbered turn inside a call transcript."""

    model_config = ConfigDict(extra="ignore")

    turn: int = Field(gt=0)
    speaker: str = Field(min_length=1)
    text: str


class TranscriptCall(BaseModel):
    """Input transcript record (one line of transcripts.jsonl)."""

    model_config = ConfigDict(extra="ignore")

    call_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    call_date: str
    turns: list[Turn] = Field(min_length=1)

    @field_validator("call_date")
    @classmethod
    def validate_call_date(cls, value: str) -> str:
        if not _CALL_DATE_RE.match(value.strip()):
            raise ValueError(f"call_date must be YYYY-MM-DD, got {value!r}")
        return value.strip()

    def turn_map(self) -> dict[int, str]:
        """Return mapping from turn number to turn text."""
        return {t.turn: t.text for t in self.turns}


class LifeEvent(BaseModel):
    """Extracted family life event anchored to transcript turns."""

    model_config = ConfigDict(extra="forbid")

    event_type: EventType
    person: PersonType
    status: StatusType
    event_date: Optional[str] = None
    evidence_turns: list[int] = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)
    needs_review: bool

    @field_validator("event_date", mode="before")
    @classmethod
    def normalize_event_date(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned or cleaned.lower() in {"null", "none", "n/a", "unknown"}:
                return None
            if not _EVENT_DATE_RE.match(cleaned):
                raise ValueError(
                    f"event_date must match YYYY-MM, YYYY, or null; got {value!r}"
                )
            return cleaned
        raise ValueError(f"event_date must be string or null; got {type(value).__name__}")

    @field_validator("evidence_turns")
    @classmethod
    def validate_evidence_turns(cls, value: list[int]) -> list[int]:
        if not value:
            raise ValueError("evidence_turns cannot be empty")
        seen: set[int] = set()
        deduped: list[int] = []
        for turn_num in value:
            if turn_num <= 0:
                raise ValueError(f"turn numbers must be positive, got {turn_num}")
            if turn_num not in seen:
                seen.add(turn_num)
                deduped.append(turn_num)
        return deduped

    @field_validator("evidence_quote")
    @classmethod
    def normalize_evidence_quote(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("evidence_quote cannot be blank")
        return cleaned


class CallPrediction(BaseModel):
    """Per-call output object written to predictions.jsonl."""

    model_config = ConfigDict(extra="forbid")

    call_id: str = Field(min_length=1)
    client_id: str = Field(min_length=1)
    events: list[LifeEvent]


def _normalize_text(text: str) -> str:
    """Normalize whitespace and smart quotes for verbatim substring checks."""
    normalized = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )
    return _WS_RE.sub(" ", normalized).strip()


def _split_quote_segments(quote: str, multi_turn: bool = False) -> list[str]:
    """Split multi-turn quotes joined by ellipses, newlines, or sentence boundaries."""
    segments = re.split(r"\s*(?:\.\.\.|…|\n|\|)\s*", quote.strip())
    if multi_turn and len(segments) == 1:
        segments = re.split(r"(?<=[.!?।])\s+", quote.strip())
    return [seg.strip(" \"'") for seg in segments if seg.strip(" \"'")]


def validate_prediction_against_call(
    prediction: CallPrediction,
    sanitized_call: TranscriptCall,
    raw_call: Optional[TranscriptCall] = None,
) -> list[str]:
    """Verify turn indices exist and quotes match verbatim words from cited turns."""
    errors: list[str] = []
    if prediction.call_id != sanitized_call.call_id:
        errors.append(
            f"call_id mismatch: expected {sanitized_call.call_id!r}, got {prediction.call_id!r}"
        )
    if prediction.client_id != sanitized_call.client_id:
        errors.append(
            f"client_id mismatch: expected {sanitized_call.client_id!r}, got {prediction.client_id!r}"
        )

    sanitized_turns = sanitized_call.turn_map()
    raw_turns = raw_call.turn_map() if raw_call else sanitized_turns

    for idx, event in enumerate(prediction.events):
        missing_turns = [t for t in event.evidence_turns if t not in sanitized_turns]
        if missing_turns:
            errors.append(
                f"events[{idx}].evidence_turns contains non-existent turns {missing_turns}"
            )
            continue

        candidate_texts = []
        for t in event.evidence_turns:
            candidate_texts.append(_normalize_text(sanitized_turns[t]))
            if t in raw_turns and raw_turns[t] != sanitized_turns[t]:
                candidate_texts.append(_normalize_text(raw_turns[t]))

        full_quote_norm = _normalize_text(event.evidence_quote)
        if any(full_quote_norm in text for text in candidate_texts):
            continue

        segments = _split_quote_segments(
            event.evidence_quote, multi_turn=len(event.evidence_turns) > 1
        )
        if not segments:
            errors.append(f"events[{idx}].evidence_quote has no verifiable text")
            continue

        unmatched = [
            seg
            for seg in segments
            if not any(_normalize_text(seg) in text for text in candidate_texts)
        ]
        if unmatched:
            errors.append(
                f"events[{idx}].evidence_quote is not verbatim from turns {event.evidence_turns}"
            )

    return errors


def load_transcripts(path: str | Path) -> list[TranscriptCall]:
    """Load and validate transcripts from a UTF-8 JSONL file."""
    file_path = Path(path)
    calls: list[TranscriptCall] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                calls.append(TranscriptCall.model_validate(data))
            except Exception as exc:
                raise ValueError(f"Invalid transcript at {file_path}:{line_no}: {exc}") from exc
    return calls


def load_predictions(path: str | Path) -> list[CallPrediction]:
    """Load and validate predictions or labels from a UTF-8 JSONL file."""
    file_path = Path(path)
    records: list[CallPrediction] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                records.append(CallPrediction.model_validate(data))
            except Exception as exc:
                raise ValueError(f"Invalid prediction JSONL at {file_path}:{line_no}: {exc}") from exc
    return records


def write_predictions_jsonl(predictions: list[CallPrediction], path: str | Path) -> None:
    """Write CallPrediction records as one JSON object per line in UTF-8."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        for pred in predictions:
            handle.write(json.dumps(pred.model_dump(), ensure_ascii=False) + "\n")
