"""Tests for PII scrubbing, medical-info filtering, and log sanitization."""

from __future__ import annotations

import json
import unittest

from src.extractor import BatchTelemetry, extract_call
from src.llm_client import LLMResponse
from src.privacy import (
    contains_health_info,
    contains_pii,
    find_sensitive_leaks,
    redact_pii,
    sanitize_call_turns,
    sanitize_log_message,
    sanitize_output_quote,
)
from src.schema import TranscriptCall, Turn


class _EchoClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.seen_prompt = user_prompt
        return LLMResponse(text=self.reply)


class PrivacyTests(unittest.TestCase):
    def test_redacts_pan_phone_aadhaar_email_without_false_positive(self) -> None:
        text = (
            "PAN ABCDE1234F hai, phone 90000 00000, alt +91 9876543210, "
            "Aadhaar 1234 5678 9012, email test.user@example.com. Date 5 tareekh se 10."
        )
        cleaned, count = redact_pii(text)
        self.assertGreaterEqual(count, 5)
        self.assertNotIn("ABCDE1234F", cleaned)
        self.assertNotIn("90000 00000", cleaned)
        self.assertNotIn("9876543210", cleaned)
        self.assertNotIn("1234 5678 9012", cleaned)
        self.assertNotIn("test.user@example.com", cleaned)
        self.assertIn("5 tareekh se 10", cleaned)
        self.assertFalse(contains_pii(cleaned))

        # Labeled ID regex must catch alphanumeric IDs without masking ordinary prose like "PAN confirm"
        prose, prose_hits = redact_pii("PAN confirm kar dijiye. Passport no Z1234567.")
        self.assertEqual(prose_hits, 1)
        self.assertIn("PAN confirm kar dijiye", prose)
        self.assertNotIn("Z1234567", prose)

    def test_health_filter_catches_medical_procedures_without_breaking_education(self) -> None:
        self.assertTrue(contains_health_info("Papa ki bypass surgery hui thi"))
        self.assertTrue(contains_health_info("Hospital mein admitted the"))
        # Education phrase should not be misclassified as a health leak
        self.assertFalse(contains_health_info("Beti medical college mein admission le rahi hai"))

    def test_postfilter_strips_health_clause_from_t12_like_quote(self) -> None:
        call = TranscriptCall(
            call_id="T12",
            client_id="CL-11",
            call_date="2026-10-14",
            turns=[
                Turn(turn=2, speaker="client", text="ABCDE1234F. Aur number bhi naya hai, 90000 00000."),
                Turn(
                    turn=4,
                    speaker="client",
                    text=(
                        "Haan, flat book kar diya hai Baner mein, possession agle saal Diwali pe milega. "
                        "Aur Papa ki bypass surgery hui thi, toh thoda cash bhi rakhna hai."
                    ),
                ),
            ],
        )
        sanitized, hits = sanitize_call_turns(call)
        self.assertEqual(hits, 2)
        self.assertNotIn("ABCDE1234F", sanitized.turns[0].text)
        self.assertNotIn("90000 00000", sanitized.turns[0].text)

        # Simulate an LLM that accidentally quotes ALL of turn 4 including bypass surgery
        leaky_reply = json.dumps(
            {
                "call_id": "T12",
                "client_id": "CL-11",
                "events": [
                    {
                        "event_type": "home_purchase",
                        "person": "self",
                        "status": "planned",
                        "event_date": "2027",
                        "evidence_turns": [4],
                        "evidence_quote": call.turns[1].text,
                        "needs_review": False,
                    }
                ],
            }
        )
        llm = _EchoClient(leaky_reply)
        telemetry = BatchTelemetry()
        pred = extract_call(call, llm, telemetry=telemetry)

        # Raw PAN/phone never sent to LLM
        self.assertNotIn("ABCDE1234F", llm.seen_prompt)
        self.assertNotIn("90000 00000", llm.seen_prompt)

        # Health sentence stripped from output quote and flagged for review
        self.assertEqual(len(pred.events), 1)
        quote = pred.events[0].evidence_quote
        self.assertIn("flat book kar diya hai Baner mein", quote)
        self.assertNotIn("bypass", quote.lower())
        self.assertNotIn("surgery", quote.lower())
        self.assertTrue(pred.events[0].needs_review)
        self.assertEqual(telemetry.privacy.output_quotes_sanitized, 1)
        self.assertEqual(find_sensitive_leaks(json.dumps(pred.model_dump())), [])

    def test_sanitize_output_quote_returns_empty_if_only_health_info(self) -> None:
        cleaned, modified = sanitize_output_quote("Papa ki bypass surgery hui thi.")
        self.assertEqual(cleaned, "")
        self.assertTrue(modified)

    def test_sanitize_log_message_masks_secrets_and_health(self) -> None:
        scrubbed = sanitize_log_message("Failed on PAN ABCDE1234F, 90000 00000, bypass surgery")
        self.assertNotIn("ABCDE1234F", scrubbed)
        self.assertNotIn("90000 00000", scrubbed)
        self.assertNotIn("surgery", scrubbed.lower())


if __name__ == "__main__":
    unittest.main()
