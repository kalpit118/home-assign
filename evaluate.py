"""Standalone evaluation CLI for computing precision and recall against labels.jsonl."""

from __future__ import annotations

import argparse
import sys

from src.evaluator import evaluate_predictions, format_eval_summary, write_eval_report
from src.schema import load_predictions


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Measure precision and recall of predictions.jsonl against labels.jsonl."
    )
    parser.add_argument(
        "--labels", default="labels.jsonl", help="Path to ground-truth labels JSONL."
    )
    parser.add_argument(
        "--predictions",
        default="predictions.jsonl",
        help="Path to model predictions JSONL.",
    )
    parser.add_argument(
        "--report-out",
        default="eval_report.json",
        help="Optional output path for JSON evaluation summary.",
    )
    args = parser.parse_args()

    labels = load_predictions(args.labels)
    predictions = load_predictions(args.predictions)
    report = evaluate_predictions(labels, predictions)

    if args.report_out:
        write_eval_report(report, args.report_out)

    print(format_eval_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
