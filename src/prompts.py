"""Prompt templates for Hinglish life-event extraction and schema error repair."""

from __future__ import annotations

import json

from src.schema import EVENT_TYPES, PERSON_TYPES, STATUS_TYPES, TranscriptCall

SYSTEM_PROMPT = f"""You extract family life events from Hindi-English (Hinglish) investment-counsellor call transcripts.
Calls may mix Romanized Hindi, Devanagari Hindi, English, and speech-to-text spelling errors.

Return ONLY valid JSON matching:
{{
  "call_id": "<string>",
  "client_id": "<string>",
  "events": [
    {{
      "event_type": "<{' | '.join(EVENT_TYPES)}>",
      "person": "<{' | '.join(PERSON_TYPES)}>",
      "status": "<{' | '.join(STATUS_TYPES)}>",
      "event_date": "<YYYY-MM, YYYY, or null>",
      "evidence_turns": [<positive integer turn numbers>],
      "evidence_quote": "<exact verbatim words from those turns>",
      "needs_review": <true | false>
    }}
  ]
}}

Strict Rules:
1. Allowed people ONLY: {', '.join(PERSON_TYPES)}.
   - Reject events for neighbors (padosi), nieces/nephews (bhanji/bhatija), cousins, friends, or colleagues.
   - For shared household events such as home_purchase discussed with a spouse, use person "self" unless the purchase is explicitly solely for another relative.
2. Allowed event_types ONLY: {', '.join(EVENT_TYPES)}.
   - Never extract medical/health issues (e.g. surgery, illness) as life events.
3. False-positive & conversation context guards:
   - Ignore idioms/jokes (e.g. "is fund se toh meri shaadi ho gayi hai").
   - Ignore hypothetical pushback where no event is planned (e.g. counsellor suggests adding a goal and client says "abhi kahan, 2-3 saal baad dekhenge agar maane toh").
   - If the counsellor states an assumption and the client corrects it, follow the client's correction.
   - Combine facts across multiple turns for the same event when needed.
4. Status definitions:
   - "planned": confirmed, booked, scheduled, admit letter received, or notice period started.
   - "tentative": actively considering/discussing without a firm commitment (always set needs_review: true).
   - "completed": already happened before call_date.
   - "cancelled": a previously planned event is called off. If the call cancels an old date AND sets a new date (reschedule), emit BOTH the cancelled old-date event and the newly planned event with their respective turns and dates.
5. Date resolution (resolve all relative dates from call_date):
   - Use "YYYY-MM" whenever month is known, "YYYY" when only year/imprecise festival is known (e.g. "next year Diwali" -> "2027" with needs_review: true), or null if unspecified.
   - For home_purchase, use the possession date if mentioned, not the booking date.
   - Do not confuse investment/redemption dates (e.g. "need cash by October") with the event date itself.
6. Evidence & Privacy:
   - evidence_quote MUST contain exact verbatim substring(s) from evidence_turns (preserving original Hinglish/Devanagari/ASR spelling). If quoting two non-adjacent turns, join with " ... ".
   - NEVER include phone numbers, PAN/ID numbers, or health/medical statements in evidence_quote or anywhere in the JSON. Copy only the event-relevant sentence/clause.
7. Set needs_review: true whenever status is "tentative", the date is festival-based/imprecise, person attribution is ambiguous, or phrasing is unclear.

Example input:
{{"call_id": "EXAMPLE", "client_id": "CL-00", "call_date": "2026-09-10", "turns": [{{"turn": 4, "speaker": "client", "text": "Bete ka admission ho gaya, January mein Dublin jaa raha hai"}}]}}
Example output:
{{"call_id": "EXAMPLE", "client_id": "CL-00", "events": [{{"event_type": "child_education", "person": "son", "status": "planned", "event_date": "2027-01", "evidence_turns": [4], "evidence_quote": "Bete ka admission ho gaya, January mein Dublin jaa raha hai", "needs_review": false}}]}}
"""


def build_extraction_prompt(sanitized_call: TranscriptCall) -> str:
    """Build user prompt containing the sanitized call JSON."""
    payload = sanitized_call.model_dump()
    return (
        "Extract all qualifying family life events from this call transcript.\n"
        "Return ONLY the JSON object.\n\n"
        f"{json.dumps(payload, ensure_ascii=False)}"
    )


def build_repair_prompt(
    sanitized_call: TranscriptCall,
    previous_reply: str,
    validation_errors: list[str],
) -> str:
    """Build a targeted correction prompt when model output fails schema/grounding checks."""
    error_lines = "\n".join(f"- {err}" for err in validation_errors)
    payload = sanitized_call.model_dump()
    return (
        "Your previous JSON output failed validation. Fix ONLY the errors listed below "
        "and return a valid JSON object matching the schema.\n\n"
        f"Validation errors:\n{error_lines}\n\n"
        f"Previous output:\n{previous_reply}\n\n"
        f"Original transcript:\n{json.dumps(payload, ensure_ascii=False)}"
    )
