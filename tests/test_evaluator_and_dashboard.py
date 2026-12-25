"""Tests for evaluation precision/recall math and HTML dashboard rendering."""

from __future__ import annotations

from pathlib import Path
import unittest

from src.aggregator import aggregate_client_events
from src.dashboard import render_dashboard_html
from src.evaluator import evaluate_predictions
from src.privacy import find_sensitive_leaks
from src.schema import CallPrediction, LifeEvent, load_predictions, load_transcripts

ROOT = Path(__file__).resolve().parent.parent


class EvaluatorAndDashboardTests(unittest.TestCase):
    def test_one_to_one_matching_prevents_duplicate_recall_inflation(self) -> None:
        ev = LifeEvent(
            event_type="wedding",
            person="daughter",
            status="planned",
            event_date="2026-12",
            evidence_turns=[4],
            evidence_quote="beti ki shaadi hai December mein.",
            needs_review=False,
        )
        gold = [CallPrediction(call_id="T01", client_id="CL-01", events=[ev])]
        pred = [CallPrediction(call_id="T01", client_id="CL-01", events=[ev, ev])]

        report = evaluate_predictions(gold, pred)
        self.assertEqual(report["strict"]["tp"], 1)
        self.assertEqual(report["strict"]["fp"], 1)
        self.assertEqual(report["strict"]["fn"], 0)
        self.assertEqual(report["strict"]["precision"], 0.5)
        self.assertEqual(report["strict"]["recall"], 1.0)

    def test_strict_vs_core_date_granularity_difference(self) -> None:
        gold = [
            CallPrediction(
                call_id="T12",
                client_id="CL-11",
                events=[
                    LifeEvent(
                        event_type="home_purchase",
                        person="self",
                        status="planned",
                        event_date="2027",
                        evidence_turns=[4],
                        evidence_quote="flat book kar diya hai Baner mein",
                        needs_review=True,
                    )
                ],
            )
        ]
        pred = [
            CallPrediction(
                call_id="T12",
                client_id="CL-11",
                events=[
                    LifeEvent(
                        event_type="home_purchase",
                        person="self",
                        status="planned",
                        event_date="2027-10",
                        evidence_turns=[4],
                        evidence_quote="flat book kar diya hai Baner mein",
                        needs_review=True,
                    )
                ],
            )
        ]
        report = evaluate_predictions(gold, pred)
        self.assertEqual(report["strict"]["f1"], 0.0)
        self.assertEqual(report["core"]["f1"], 1.0)
        self.assertEqual(report["date_accuracy_on_core_matches"], 0.0)

    def test_dashboard_renders_svg_charts_and_escapes_script_tags(self) -> None:
        calls = load_transcripts(ROOT / "transcripts.jsonl")
        labels = load_predictions(ROOT / "labels.jsonl")
        # Inject an XSS-like quote inside an in-memory prediction copy to verify escaping
        preds = list(labels)
        preds[0] = preds[0].model_copy(
            update={
                "events": [
                    preds[0].events[0].model_copy(
                        update={"evidence_quote": '</script><script>alert("xss")</script>'}
                    )
                ]
            }
        )
        client_events = aggregate_client_events(preds, calls)
        eval_report = evaluate_predictions(labels, preds)
        html_out = render_dashboard_html(
            client_events=client_events,
            eval_report=eval_report,
            telemetry={"privacy": {"pii_masked_in_inputs": 2, "output_quotes_sanitized": 0, "events_dropped_sensitive": 0}},
        )
        self.assertIn("<svg", html_out)
        self.assertIn("Counsellor Action Horizon", html_out)
        self.assertIn("axis-label-highlight", html_out)
        self.assertIn("#dc2626", html_out)
        self.assertIn('ev.event_type === "wedding" || ev.event_type === "birth"', html_out)
        self.assertIn("True Positive", html_out)
        self.assertNotIn('</script><script>alert("xss")', html_out)
        self.assertEqual(find_sensitive_leaks(html_out), [])


if __name__ == "__main__":
    unittest.main()
