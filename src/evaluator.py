"""Evaluation metrics (Precision, Recall, F1) using 1-to-1 event matching per call."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from src.schema import EVENT_TYPES, CallPrediction, LifeEvent


def _safe_div(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def is_strict_match(gold: LifeEvent, pred: LifeEvent) -> bool:
    """Strict match: event_type, person, status, and event_date all match exactly."""
    return (
        gold.event_type == pred.event_type
        and gold.person == pred.person
        and gold.status == pred.status
        and gold.event_date == pred.event_date
    )


def is_core_match(gold: LifeEvent, pred: LifeEvent) -> bool:
    """Core match: event_type, person, and status match (ignoring date granularity diffs)."""
    return (
        gold.event_type == pred.event_type
        and gold.person == pred.person
        and gold.status == pred.status
    )


def _match_events(
    gold_events: list[LifeEvent],
    pred_events: list[LifeEvent],
    matcher: Callable[[LifeEvent, LifeEvent], bool],
) -> tuple[list[tuple[LifeEvent, LifeEvent]], list[LifeEvent], list[LifeEvent]]:
    """Perform 1-to-1 greedy matching per call so duplicates cannot inflate recall."""
    matched_pairs: list[tuple[LifeEvent, LifeEvent]] = []
    used_pred_indices: set[int] = set()
    unmatched_gold: list[LifeEvent] = []

    for g_ev in gold_events:
        match_idx: int | None = None
        for idx, p_ev in enumerate(pred_events):
            if idx not in used_pred_indices and matcher(g_ev, p_ev):
                match_idx = idx
                break
        if match_idx is not None:
            used_pred_indices.add(match_idx)
            matched_pairs.append((g_ev, pred_events[match_idx]))
        else:
            unmatched_gold.append(g_ev)

    unmatched_preds = [
        p_ev for idx, p_ev in enumerate(pred_events) if idx not in used_pred_indices
    ]
    return matched_pairs, unmatched_preds, unmatched_gold


def _brief_event(ev: LifeEvent) -> dict[str, Any]:
    """Summarize an event for diagnostics without storing raw transcript quotes."""
    return {
        "event_type": ev.event_type,
        "person": ev.person,
        "status": ev.status,
        "event_date": ev.event_date,
        "needs_review": ev.needs_review,
    }


def evaluate_predictions(
    labels: list[CallPrediction],
    predictions: list[CallPrediction],
) -> dict[str, Any]:
    """Evaluate predictions against hand-labeled ground truth across Strict and Core tiers."""
    preds_by_call = {p.call_id: p for p in predictions}

    strict_tp = strict_fp = strict_fn = 0
    core_tp = core_fp = core_fn = 0
    core_date_exact = 0
    review_exact = 0

    empty_gold_calls = 0
    false_alarm_calls = 0

    by_type_counts: dict[str, dict[str, int]] = {
        et: {"tp": 0, "fp": 0, "fn": 0} for et in EVENT_TYPES
    }
    per_call_rows: list[dict[str, Any]] = []

    for gold in labels:
        pred = preds_by_call.get(
            gold.call_id,
            CallPrediction(call_id=gold.call_id, client_id=gold.client_id, events=[]),
        )

        if not gold.events:
            empty_gold_calls += 1
            if pred.events:
                false_alarm_calls += 1

        s_matches, s_fps, s_fns = _match_events(
            gold.events, pred.events, is_strict_match
        )
        c_matches, c_fps, c_fns = _match_events(
            gold.events, pred.events, is_core_match
        )

        strict_tp += len(s_matches)
        strict_fp += len(s_fps)
        strict_fn += len(s_fns)

        core_tp += len(c_matches)
        core_fp += len(c_fps)
        core_fn += len(c_fns)

        for g_ev, p_ev in c_matches:
            if g_ev.event_date == p_ev.event_date:
                core_date_exact += 1
            if g_ev.needs_review == p_ev.needs_review:
                review_exact += 1

        for g_ev, _ in s_matches:
            by_type_counts[g_ev.event_type]["tp"] += 1
        for p_ev in s_fps:
            by_type_counts[p_ev.event_type]["fp"] += 1
        for g_ev in s_fns:
            by_type_counts[g_ev.event_type]["fn"] += 1

        per_call_rows.append(
            {
                "call_id": gold.call_id,
                "client_id": gold.client_id,
                "gold_count": len(gold.events),
                "pred_count": len(pred.events),
                "strict_tp": len(s_matches),
                "strict_fp": len(s_fps),
                "strict_fn": len(s_fns),
                "core_tp": len(c_matches),
                "false_positives": [_brief_event(e) for e in s_fps],
                "false_negatives": [_brief_event(e) for e in s_fns],
            }
        )

    by_event_type = {
        et: _compute_prf(counts["tp"], counts["fp"], counts["fn"])
        for et, counts in by_type_counts.items()
    }

    return {
        "matching_criteria": {
            "strict": "1-to-1 per-call match on (event_type, person, status, event_date).",
            "core": "1-to-1 per-call match on (event_type, person, status) ignoring date granularity.",
        },
        "total_labeled_calls": len(labels),
        "strict": _compute_prf(strict_tp, strict_fp, strict_fn),
        "core": _compute_prf(core_tp, core_fp, core_fn),
        "date_accuracy_on_core_matches": _safe_div(core_date_exact, core_tp),
        "needs_review_agreement_on_core_matches": _safe_div(review_exact, core_tp),
        "negative_calls": {
            "total_empty_gold_calls": empty_gold_calls,
            "false_alarm_calls": false_alarm_calls,
            "specificity": _safe_div(
                empty_gold_calls - false_alarm_calls, empty_gold_calls
            ),
        },
        "by_event_type": by_event_type,
        "per_call": per_call_rows,
    }


def write_eval_report(report: dict[str, Any], path: str | Path) -> None:
    """Write evaluation report JSON in UTF-8."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def format_eval_summary(report: dict[str, Any]) -> str:
    """Format a readable CLI summary of precision, recall, and per-call mismatches."""
    strict = report["strict"]
    core = report["core"]
    neg = report["negative_calls"]

    lines = [
        "=== Evaluation Report ===",
        f"Matching (Strict): {report['matching_criteria']['strict']}",
        (
            f"Strict -> Precision: {strict['precision']:.2%} | "
            f"Recall: {strict['recall']:.2%} | F1: {strict['f1']:.2%} "
            f"(TP={strict['tp']}, FP={strict['fp']}, FN={strict['fn']})"
        ),
        (
            f"Core   -> Precision: {core['precision']:.2%} | "
            f"Recall: {core['recall']:.2%} | F1: {core['f1']:.2%} "
            f"(TP={core['tp']}, FP={core['fp']}, FN={core['fn']})"
        ),
        (
            f"Date exactness on core matches: {report['date_accuracy_on_core_matches']:.2%} | "
            f"needs_review agreement: {report['needs_review_agreement_on_core_matches']:.2%}"
        ),
        (
            f"Empty-event calls specificity: {neg['specificity']:.2%} "
            f"({neg['total_empty_gold_calls'] - neg['false_alarm_calls']}/"
            f"{neg['total_empty_gold_calls']} clean)"
        ),
        "",
        "Per-call audit:",
    ]

    for row in report["per_call"]:
        status_tag = (
            "PASS" if row["strict_fp"] == 0 and row["strict_fn"] == 0 else "MISMATCH"
        )
        lines.append(
            f"  {row['call_id']} ({row['client_id']}) [{status_tag}] "
            f"gold={row['gold_count']} pred={row['pred_count']} "
            f"TP={row['strict_tp']} FP={row['strict_fp']} FN={row['strict_fn']}"
        )
        for fp in row["false_positives"]:
            lines.append(f"    + FP: {fp}")
        for fn in row["false_negatives"]:
            lines.append(f"    - FN: {fn}")

    return "\n".join(lines)
