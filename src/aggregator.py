"""Chronological cross-call aggregation to produce the current client view (client_events.json)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from src.schema import CallPrediction, LifeEvent, TranscriptCall

_WITHIN_CALL_STATUS_ORDER = {
    "completed": 0,
    "cancelled": 1,
    "tentative": 2,
    "planned": 3,
}


def _find_updatable_record(
    records: list[dict[str, Any]],
    incoming: LifeEvent,
    call_id: str,
) -> dict[str, Any] | None:
    """Find the prior client record that an incoming event supersedes or updates."""
    for rec in reversed(records):
        if rec["event_type"] != incoming.event_type or rec["person"] != incoming.person:
            continue

        prior_status = rec["status"]
        # Active plans/tentative discussions are always superseded by later updates.
        if prior_status in {"planned", "tentative"}:
            return rec

        # A reschedule inside the same or a later call updates a cancelled event to planned/tentative.
        if prior_status == "cancelled" and incoming.status in {"planned", "tentative"}:
            if call_id in rec["source_calls"] or rec["event_date"] != incoming.event_date:
                return rec

        # Repeated mention of the exact same completed milestone merges cleanly.
        if prior_status == "completed" and incoming.status == "completed":
            if rec["event_date"] == incoming.event_date or incoming.event_date is None:
                return rec

    return None


def _snapshot_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Create a concise historical state snapshot before overwriting a record."""
    return {
        "status": rec["status"],
        "event_date": rec["event_date"],
        "call_id": rec["last_call_id"],
        "call_date": rec["last_call_date"],
        "evidence_turns": rec["evidence_turns"],
        "evidence_quote": rec["evidence_quote"],
        "needs_review": rec["needs_review"],
    }


def aggregate_client_events(
    predictions: list[CallPrediction],
    calls: list[TranscriptCall],
) -> dict[str, Any]:
    """Combine per-call predictions chronologically into one current state per client."""
    call_dates = {c.call_id: c.call_date for c in calls}
    preds_by_client: dict[str, list[CallPrediction]] = defaultdict(list)

    # Ensure every client from input transcripts exists in the output even with 0 events.
    all_client_calls: dict[str, list[str]] = defaultdict(list)
    for call in sorted(calls, key=lambda c: (c.call_date, c.call_id)):
        all_client_calls[call.client_id].append(call.call_id)

    for pred in predictions:
        preds_by_client[pred.client_id].append(pred)
        if pred.call_id not in all_client_calls[pred.client_id]:
            all_client_calls[pred.client_id].append(pred.call_id)

    clients_output: dict[str, Any] = {}
    status_counts: Counter[str] = Counter()
    total_current_events = 0
    needs_review_count = 0

    for client_id in sorted(all_client_calls):
        client_preds = sorted(
            preds_by_client.get(client_id, []),
            key=lambda p: (call_dates.get(p.call_id, ""), p.call_id),
        )
        records: list[dict[str, Any]] = []

        for pred in client_preds:
            c_date = call_dates.get(pred.call_id, "")
            ordered_events = sorted(
                pred.events,
                key=lambda ev: _WITHIN_CALL_STATUS_ORDER.get(ev.status, 99),
            )
            for event in ordered_events:
                existing = _find_updatable_record(records, event, pred.call_id)
                if existing is None:
                    records.append(
                        {
                            "event_type": event.event_type,
                            "person": event.person,
                            "status": event.status,
                            "event_date": event.event_date,
                            "evidence_turns": list(event.evidence_turns),
                            "evidence_quote": event.evidence_quote,
                            "needs_review": event.needs_review,
                            "last_call_id": pred.call_id,
                            "last_call_date": c_date,
                            "source_calls": [pred.call_id],
                            "history": [],
                        }
                    )
                else:
                    existing["history"].append(_snapshot_record(existing))
                    existing["status"] = event.status
                    existing["event_date"] = event.event_date
                    existing["evidence_turns"] = list(event.evidence_turns)
                    existing["evidence_quote"] = event.evidence_quote
                    existing["needs_review"] = event.needs_review
                    existing["last_call_id"] = pred.call_id
                    existing["last_call_date"] = c_date
                    if pred.call_id not in existing["source_calls"]:
                        existing["source_calls"].append(pred.call_id)

        for rec in records:
            total_current_events += 1
            status_counts[rec["status"]] += 1
            if rec["needs_review"]:
                needs_review_count += 1

        call_ids = all_client_calls[client_id]
        last_call_date = max(
            (call_dates.get(cid, "") for cid in call_ids), default=""
        )
        clients_output[client_id] = {
            "client_id": client_id,
            "call_ids": call_ids,
            "last_call_date": last_call_date,
            "events": records,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total_clients": len(clients_output),
            "total_calls": len(calls),
            "total_current_events": total_current_events,
            "needs_review_count": needs_review_count,
            "status_counts": dict(status_counts),
        },
        "clients": clients_output,
    }


def write_client_events_json(client_events: dict[str, Any], path: str | Path) -> None:
    """Write aggregated client_events.json in formatted UTF-8 JSON."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(client_events, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
