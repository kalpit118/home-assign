"""Tests for schema validation, verbatim quote checks, and malformed-reply repair."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from src.extractor import BatchTelemetry, extract_batch, extract_call
from src.llm_client import LLMError, LLMResponse
from src.privacy import find_sensitive_leaks
from src.schema import (
    TranscriptCall,
    Turn,
    load_predictions,
    load_transcripts,
    validate_prediction_against_call,
)

ROOT = Path(__file__).resolve().parent.parent


class FakeLLMClient:
    """Deterministic stub returning scripted responses in sequence."""

    def __init__(self, outputs: list[str | Exception]) -> None:
        self.outputs = list(outputs)
        self.calls: list[str] = []

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append(user_prompt)
        if not self.outputs:
            raise AssertionError("FakeLLMClient ran out of scripted responses")
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, prompt_tokens=100, output_tokens=40, latency_ms=12.0)


class SchemaAndRepairTests(unittest.TestCase):
    def test_gold_labels_validate_against_transcripts_and_privacy(self) -> None:
        calls = {c.call_id: c for c in load_transcripts(ROOT / "transcripts.jsonl")}
        labels = load_predictions(ROOT / "labels.jsonl")
        self.assertEqual(len(labels), 12)
        for lbl in labels:
            self.assertIn(lbl.call_id, calls)
            errors = validate_prediction_against_call(lbl, calls[lbl.call_id])
            self.assertEqual(errors, [], f"Label error in {lbl.call_id}: {errors}")
            leaks = find_sensitive_leaks(json.dumps(lbl.model_dump(), ensure_ascii=False))
            self.assertEqual(leaks, [], f"Privacy leak in {lbl.call_id}: {leaks}")

    def test_parses_code_fenced_json_with_trailing_comma(self) -> None:
        call = TranscriptCall(
            call_id="TX1",
            client_id="CX1",
            call_date="2026-09-10",
            turns=[Turn(turn=1, speaker="client", text="Beti ki shaadi December mein hai.")],
        )
        fenced = (
            "Here is the JSON:\n```json\n"
            '{"call_id": "TX1", "client_id": "CX1", "events": [{'
            '"event_type": "wedding", "person": "daughter", "status": "planned", '
            '"event_date": "2026-12", "evidence_turns": [1], '
            '"evidence_quote": "Beti ki shaadi December mein hai.", "needs_review": false,},]}\n```'
        )
        llm = FakeLLMClient([fenced])
        pred = extract_call(call, llm)
        self.assertEqual(len(pred.events), 1)
        self.assertEqual(pred.events[0].event_date, "2026-12")

    def test_repairs_invalid_date_and_paraphrased_quote(self) -> None:
        call = TranscriptCall(
            call_id="TX2",
            client_id="CX2",
            call_date="2026-09-10",
            turns=[Turn(turn=2, speaker="client", text="Agle saal March mein retire ho raha hoon.")],
        )
        bad_reply = json.dumps(
            {
                "call_id": "TX2",
                "client_id": "CX2",
                "events": [
                    {
                        "event_type": "retirement",
                        "person": "self",
                        "status": "planned",
                        "event_date": "2027-13",  # invalid month
                        "evidence_turns": [2],
                        "evidence_quote": "Retiring next March",  # not verbatim
                        "needs_review": False,
                    }
                ],
            }
        )
        fixed_reply = json.dumps(
            {
                "call_id": "TX2",
                "client_id": "CX2",
                "events": [
                    {
                        "event_type": "retirement",
                        "person": "self",
                        "status": "planned",
                        "event_date": "2027-03",
                        "evidence_turns": [2],
                        "evidence_quote": "Agle saal March mein retire ho raha hoon.",
                        "needs_review": False,
                    }
                ],
            }
        )
        llm = FakeLLMClient([bad_reply, fixed_reply])
        telemetry = BatchTelemetry()
        pred = extract_call(call, llm, telemetry=telemetry, max_repairs=2)

        self.assertEqual(telemetry.repair_attempts, 1)
        self.assertEqual(telemetry.repair_successes, 1)
        self.assertEqual(telemetry.validation_fallbacks, 0)
        self.assertEqual(pred.events[0].event_date, "2027-03")
        self.assertIn("2027-13", llm.calls[1])

    def test_persistent_malformed_output_falls_back_without_crashing_batch(self) -> None:
        calls = [
            TranscriptCall(
                call_id="TX3",
                client_id="CX3",
                call_date="2026-09-10",
                turns=[Turn(turn=1, speaker="client", text="Hello.")],
            ),
            TranscriptCall(
                call_id="TX4",
                client_id="CX4",
                call_date="2026-09-10",
                turns=[Turn(turn=1, speaker="client", text="Haan, bete ka admission ho gaya January mein.")],
            ),
        ]
        llm = FakeLLMClient(
            [
                "not json at all",
                "still broken {",
                '{"bad": true}',
                '{"call_id": "TX4", "client_id": "CX4", "events": []}',
            ]
        )
        preds, telemetry = extract_batch(calls, llm, max_repairs=2)
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0].events, [])
        self.assertEqual(telemetry.validation_fallbacks, 1)
        self.assertEqual(preds[1].call_id, "TX4")

    def test_llm_error_isolates_failed_call(self) -> None:
        call = TranscriptCall(
            call_id="TX5",
            client_id="CX5",
            call_date="2026-09-10",
            turns=[Turn(turn=1, speaker="client", text="Hi")],
        )
        llm = FakeLLMClient([LLMError("Rate limit exceeded")])
        telemetry = BatchTelemetry()
        pred = extract_call(call, llm, telemetry=telemetry)
        self.assertEqual(pred.events, [])
        self.assertEqual(telemetry.validation_fallbacks, 1)


if __name__ == "__main__":
    unittest.main()
