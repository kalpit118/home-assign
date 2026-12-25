"""Tests for chronological cross-call client state aggregation."""

from __future__ import annotations

import unittest

from src.aggregator import aggregate_client_events
from src.schema import CallPrediction, LifeEvent, TranscriptCall, Turn


def _dummy_call(call_id: str, client_id: str, call_date: str) -> TranscriptCall:
    return TranscriptCall(
        call_id=call_id,
        client_id=client_id,
        call_date=call_date,
        turns=[Turn(turn=1, speaker="client", text="dummy")],
    )


class AggregatorTests(unittest.TestCase):
    def test_reschedule_across_calls_t01_and_t09(self) -> None:
        # Provide calls out of chronological order to ensure sorting by call_date works
        calls = [
            _dummy_call("T09", "CL-01", "2026-10-20"),
            _dummy_call("T01", "CL-01", "2026-08-12"),
            _dummy_call("T02", "CL-02", "2026-08-19"),
        ]
        preds = [
            CallPrediction(
                call_id="T09",
                client_id="CL-01",
                events=[
                    LifeEvent(
                        event_type="wedding",
                        person="daughter",
                        status="planned",
                        event_date="2027-02",
                        evidence_turns=[4],
                        evidence_quote="Ab February mein karenge.",
                        needs_review=False,
                    ),
                    LifeEvent(
                        event_type="wedding",
                        person="daughter",
                        status="cancelled",
                        event_date="2026-12",
                        evidence_turns=[2],
                        evidence_quote="woh December wali date cancel ho gayi.",
                        needs_review=False,
                    ),
                ],
            ),
            CallPrediction(
                call_id="T01",
                client_id="CL-01",
                events=[
                    LifeEvent(
                        event_type="wedding",
                        person="daughter",
                        status="planned",
                        event_date="2026-12",
                        evidence_turns=[4],
                        evidence_quote="beti ki shaadi hai December mein.",
                        needs_review=False,
                    )
                ],
            ),
            CallPrediction(call_id="T02", client_id="CL-02", events=[]),
        ]

        result = aggregate_client_events(preds, calls)
        cl01 = result["clients"]["CL-01"]
        self.assertEqual(cl01["call_ids"], ["T01", "T09"])
        self.assertEqual(len(cl01["events"]), 1)

        ev = cl01["events"][0]
        self.assertEqual(ev["status"], "planned")
        self.assertEqual(ev["event_date"], "2027-02")
        self.assertEqual(ev["last_call_id"], "T09")
        self.assertEqual(ev["source_calls"], ["T01", "T09"])
        self.assertEqual(len(ev["history"]), 2)
        self.assertEqual(ev["history"][0]["status"], "planned")
        self.assertEqual(ev["history"][0]["event_date"], "2026-12")
        self.assertEqual(ev["history"][1]["status"], "cancelled")

        # Empty-event client still present in client_events.json
        self.assertEqual(result["clients"]["CL-02"]["events"], [])

    def test_standalone_cancellation_updates_prior_planned_event(self) -> None:
        calls = [
            _dummy_call("C1", "CL-A", "2026-08-01"),
            _dummy_call("C2", "CL-A", "2026-09-01"),
        ]
        preds = [
            CallPrediction(
                call_id="C1",
                client_id="CL-A",
                events=[
                    LifeEvent(
                        event_type="home_purchase",
                        person="self",
                        status="planned",
                        event_date="2027-05",
                        evidence_turns=[1],
                        evidence_quote="Flat le rahe hain.",
                        needs_review=False,
                    )
                ],
            ),
            CallPrediction(
                call_id="C2",
                client_id="CL-A",
                events=[
                    LifeEvent(
                        event_type="home_purchase",
                        person="self",
                        status="cancelled",
                        event_date="2027-05",
                        evidence_turns=[1],
                        evidence_quote="Flat cancel kar diya.",
                        needs_review=False,
                    )
                ],
            ),
        ]
        result = aggregate_client_events(preds, calls)
        ev = result["clients"]["CL-A"]["events"][0]
        self.assertEqual(ev["status"], "cancelled")
        self.assertEqual(len(ev["history"]), 1)

    def test_completed_milestone_is_not_overwritten_by_future_new_event(self) -> None:
        calls = [
            _dummy_call("C1", "CL-B", "2025-06-01"),
            _dummy_call("C2", "CL-B", "2026-10-01"),
        ]
        preds = [
            CallPrediction(
                call_id="C1",
                client_id="CL-B",
                events=[
                    LifeEvent(
                        event_type="birth",
                        person="grandchild",
                        status="completed",
                        event_date="2025-05",
                        evidence_turns=[1],
                        evidence_quote="Pota hua.",
                        needs_review=False,
                    )
                ],
            ),
            CallPrediction(
                call_id="C2",
                client_id="CL-B",
                events=[
                    LifeEvent(
                        event_type="birth",
                        person="grandchild",
                        status="planned",
                        event_date="2027-03",
                        evidence_turns=[1],
                        evidence_quote="Agle saal ek aur grandchild aane wala hai.",
                        needs_review=False,
                    )
                ],
            ),
        ]
        result = aggregate_client_events(preds, calls)
        self.assertEqual(len(result["clients"]["CL-B"]["events"]), 2)


if __name__ == "__main__":
    unittest.main()
