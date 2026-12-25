"""One-command CLI pipeline: extract -> validate/repair -> aggregate -> evaluate -> dashboard."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import webbrowser

from src.aggregator import aggregate_client_events, write_client_events_json
from src.dashboard import write_dashboard_html
from src.evaluator import evaluate_predictions, format_eval_summary, write_eval_report
from src.extractor import extract_batch
from src.llm_client import create_llm_client
from src.privacy import find_sensitive_leaks
from src.schema import (
    load_predictions,
    load_transcripts,
    write_predictions_jsonl,
)


def _verify_outputs_clean(paths: list[Path]) -> list[str]:
    """Scan generated artifacts for any accidental PII or health-term leakage."""
    findings: list[str] = []
    for file_path in paths:
        if not file_path.exists():
            continue
        text = file_path.read_text(encoding="utf-8")
        leaks = find_sensitive_leaks(text)
        if leaks:
            findings.append(f"{file_path.name}: {', '.join(leaks)}")
    return findings


def _serve_dashboard(dashboard_path: Path, port: int = 8765) -> None:
    handler = partial(SimpleHTTPRequestHandler, directory=str(dashboard_path.parent))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/{dashboard_path.name}"
    print(f"Serving dashboard at {url} (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard server stopped.")
    finally:
        server.server_close()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Run the full Hinglish life-events extraction pipeline on a JSONL file."
    )
    parser.add_argument(
        "input_pos",
        nargs="?",
        default=None,
        help="Path to input transcripts JSONL file (optional positional form).",
    )
    parser.add_argument(
        "--input",
        "-i",
        dest="input_flag",
        default=None,
        help="Path to input transcripts JSONL file (defaults to transcripts.jsonl).",
    )
    parser.add_argument(
        "--predictions-out",
        default="predictions.jsonl",
        help="Output path for per-call predictions JSONL.",
    )
    parser.add_argument(
        "--client-events-out",
        default="client_events.json",
        help="Output path for aggregated client_events JSON.",
    )
    parser.add_argument(
        "--dashboard-out",
        default="dashboard.html",
        help="Output path for interactive HTML dashboard.",
    )
    parser.add_argument(
        "--labels",
        default=None,
        help="Optional labels JSONL path to evaluate precision and recall.",
    )
    parser.add_argument(
        "--eval-out",
        default="eval_report.json",
        help="Output path for JSON evaluation summary when evaluation runs.",
    )
    parser.add_argument("--provider", default=None, help="LLM provider override.")
    parser.add_argument("--model", default=None, help="LLM model override.")
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=2,
        help="Maximum schema repair attempts per call.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start a local HTTP server and open dashboard.html in your browser.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_flag or args.input_pos or "transcripts.jsonl")
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    calls = load_transcripts(input_path)
    llm_client = create_llm_client(provider=args.provider, model=args.model)
    try:
        predictions, telemetry = extract_batch(
            calls, llm_client, max_repairs=args.max_repairs
        )
    finally:
        if hasattr(llm_client, "close"):
            llm_client.close()

    pred_path = Path(args.predictions_out)
    client_path = Path(args.client_events_out)
    dash_path = Path(args.dashboard_out)

    write_predictions_jsonl(predictions, pred_path)
    client_events = aggregate_client_events(predictions, calls)
    write_client_events_json(client_events, client_path)

    eval_report = None
    labels_path: Path | None = Path(args.labels) if args.labels else None
    if labels_path is None and Path("labels.jsonl").exists():
        default_labels = load_predictions("labels.jsonl")
        input_ids = {c.call_id for c in calls}
        label_ids = {lbl.call_id for lbl in default_labels}
        if input_ids and input_ids == label_ids:
            labels_path = Path("labels.jsonl")

    if labels_path is not None and labels_path.exists():
        labels = load_predictions(labels_path)
        eval_report = evaluate_predictions(labels, predictions)
        write_eval_report(eval_report, args.eval_out)

    telemetry_dict = asdict(telemetry)
    write_dashboard_html(
        client_events,
        dash_path,
        eval_report=eval_report,
        telemetry=telemetry_dict,
    )

    audit_paths = [pred_path, client_path, dash_path]
    if eval_report is not None:
        audit_paths.append(Path(args.eval_out))
    leak_findings = _verify_outputs_clean(audit_paths)

    print("=== Pipeline Summary ===")
    print(f"Input: {input_path} ({telemetry.calls_processed} calls)")
    print(f"Events extracted: {telemetry.events_extracted}")
    print(
        f"Repairs: {telemetry.repair_successes}/{telemetry.repair_attempts} succeeded | "
        f"Fallbacks: {telemetry.validation_fallbacks} | HTTP retries: {telemetry.llm_retries}"
    )
    print(
        f"Tokens: prompt={telemetry.prompt_tokens}, output={telemetry.output_tokens} | "
        f"Latency: {telemetry.total_latency_ms:.0f} ms"
    )
    print(
        f"Privacy scrubs: input_pii={telemetry.privacy.pii_masked_in_inputs}, "
        f"output_quotes={telemetry.privacy.output_quotes_sanitized}, "
        f"dropped_sensitive={telemetry.privacy.events_dropped_sensitive}"
    )
    if leak_findings:
        print(f"WARNING - Privacy audit findings: {leak_findings}", file=sys.stderr)
    else:
        print("Privacy audit: 0 sensitive leaks detected in generated outputs.")

    for warning in telemetry.warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    print(
        f"Outputs written: {pred_path}, {client_path}, {dash_path}"
        + (f", {args.eval_out}" if eval_report else "")
    )
    if eval_report:
        print()
        print(format_eval_summary(eval_report))

    if args.serve:
        _serve_dashboard(dash_path)

    if telemetry.calls_processed > 0 and telemetry.llm_failures == telemetry.calls_processed:
        print(
            "Error: All LLM calls failed. Check your API key / LLM_MODEL configuration in .env.",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
