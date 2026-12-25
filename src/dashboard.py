"""Self-contained interactive HTML dashboard with inline SVG charts (zero external deps)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import json
from pathlib import Path
from typing import Any

from src.schema import EVENT_TYPES, PERSON_TYPES, STATUS_TYPES

_HIGHLIGHT_EVENT_TYPES = {"wedding", "birth"}
_HIGHLIGHT_COLOR = "#dc2626"

_STATUS_COLORS = {
    "planned": "#10b981",
    "tentative": "#f59e0b",
    "completed": "#64748b",
    "cancelled": "#ef4444",
}

_STATUS_LABELS = {
    "planned": "Planned",
    "tentative": "Tentative",
    "completed": "Completed",
    "cancelled": "Cancelled",
}


def _safe_json_for_script(data: Any) -> str:
    """Serialize JSON safely for inline <script> blocks without risking tag breakout."""
    return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")


def _sort_date_bucket(bucket: str) -> tuple[int, str]:
    if bucket == "Unscheduled":
        return (2, "9999-99")
    if len(bucket) == 4:
        return (0, f"{bucket}-12")
    return (0, bucket)


def _build_timeline_svg(events: list[dict[str, Any]]) -> str:
    """Render an inline SVG stacked bar chart of client events by target month/year."""
    if not events:
        return '<div class="empty-chart">No events available for timeline.</div>'

    buckets: dict[str, Counter[str]] = defaultdict(Counter)
    for ev in events:
        bucket = ev.get("event_date") or "Unscheduled"
        buckets[bucket][ev["status"]] += 1

    sorted_buckets = sorted(buckets.keys(), key=_sort_date_bucket)
    max_total = max(sum(buckets[b].values()) for b in sorted_buckets) or 1

    width = max(560, 110 + len(sorted_buckets) * 76)
    height = 240
    pad_left = 42
    pad_right = 20
    pad_top = 24
    pad_bottom = 44
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom
    slot_w = plot_w / len(sorted_buckets)
    bar_w = min(44.0, slot_w * 0.62)

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
        f'aria-label="Events by date and status">'
    ]

    # Grid lines
    for tick in range(max_total + 1):
        y = pad_top + plot_h - (tick / max_total) * plot_h
        parts.append(
            f'<line x1="{pad_left}" y1="{y:.1f}" x2="{width - pad_right}" '
            f'y2="{y:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3" />'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{tick}</text>'
        )

    for idx, bucket in enumerate(sorted_buckets):
        cx = pad_left + idx * slot_w + slot_w / 2
        x = cx - bar_w / 2
        current_y = pad_top + plot_h

        for status in STATUS_TYPES:
            count = buckets[bucket][status]
            if count <= 0:
                continue
            seg_h = (count / max_total) * plot_h
            current_y -= seg_h
            color = _STATUS_COLORS[status]
            tooltip = html.escape(f"{bucket} | {_STATUS_LABELS[status]}: {count}")
            parts.append(
                f'<rect x="{x:.1f}" y="{current_y:.1f}" width="{bar_w:.1f}" '
                f'height="{seg_h:.1f}" rx="3" fill="{color}">'
                f"<title>{tooltip}</title></rect>"
            )

        total = sum(buckets[bucket].values())
        parts.append(
            f'<text x="{cx:.1f}" y="{current_y - 6:.1f}" text-anchor="middle" '
            f'class="bar-total">{total}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 16}" text-anchor="middle" '
            f'class="axis-label">{html.escape(bucket)}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_horizontal_bars_svg(
    counts: Counter[str],
    categories: tuple[str, ...],
    bar_color: str,
    aria_label: str,
    highlight_categories: set[str] | None = None,
    highlight_color: str = _HIGHLIGHT_COLOR,
) -> str:
    """Render a clean inline SVG horizontal bar chart for categorical counts."""
    highlights = highlight_categories or set()
    max_val = max((counts.get(cat, 0) for cat in categories), default=0) or 1
    row_h = 34
    pad_top = 12
    pad_left = 128
    pad_right = 44
    width = 480
    height = pad_top + len(categories) * row_h + 12
    plot_w = width - pad_left - pad_right

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" '
        f'aria-label="{html.escape(aria_label)}">'
    ]
    for idx, cat in enumerate(categories):
        val = counts.get(cat, 0)
        y = pad_top + idx * row_h
        bar_len = (val / max_val) * plot_w if val > 0 else 0
        label = html.escape(cat.replace("_", " ").title())
        is_highlighted = cat in highlights
        label_cls = "axis-label axis-label-highlight" if is_highlighted else "axis-label"
        total_cls = "bar-total bar-total-highlight" if is_highlighted else "bar-total"
        fill_color = highlight_color if is_highlighted else bar_color
        parts.append(
            f'<text x="{pad_left - 10}" y="{y + 18}" text-anchor="end" '
            f'class="{label_cls}">{label}</text>'
        )
        parts.append(
            f'<rect x="{pad_left}" y="{y + 5}" width="{plot_w}" height="18" '
            f'rx="4" fill="#f1f5f9" />'
        )
        if bar_len > 0:
            parts.append(
                f'<rect x="{pad_left}" y="{y + 5}" width="{bar_len:.1f}" '
                f'height="18" rx="4" fill="{fill_color}"><title>{label}: {val}</title></rect>'
            )
        parts.append(
            f'<text x="{pad_left + plot_w + 8}" y="{y + 18}" '
            f'class="{total_cls}">{val}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _build_eval_panel_html(eval_report: dict[str, Any] | None) -> str:
    """Render evaluation precision/recall/F1 metrics and per-call audit strip."""
    if not eval_report:
        return (
            '<section class="card">'
            "<h2>Evaluation Metrics</h2>"
            '<p class="muted">Run with <code>--labels labels.jsonl</code> to compute '
            "Precision, Recall, F1, and per-call diagnostics.</p>"
            "</section>"
        )

    strict = eval_report["strict"]
    core = eval_report["core"]
    neg = eval_report["negative_calls"]

    def _meter(label: str, val: float, color: str) -> str:
        pct = f"{val * 100:.1f}%"
        return (
            '<div class="meter-row">'
            f'<div class="meter-head"><span>{html.escape(label)}</span>'
            f"<strong>{pct}</strong></div>"
            '<div class="meter-track">'
            f'<div class="meter-fill" style="width:{val * 100:.1f}%;background:{color};"></div>'
            "</div></div>"
        )

    per_call_rows = eval_report.get("per_call", [])
    call_badges = []
    for row in per_call_rows:
        is_clean = row["strict_fp"] == 0 and row["strict_fn"] == 0
        cls = "badge-pass" if is_clean else "badge-warn"
        detail = (
            "Exact Match"
            if is_clean
            else f"FP:{row['strict_fp']} FN:{row['strict_fn']}"
        )
        call_badges.append(
            f'<div class="audit-chip {cls}">'
            f"<strong>{html.escape(row['call_id'])}</strong>"
            f"<span>{html.escape(detail)}</span>"
            "</div>"
        )

    id_range = (
        f"{html.escape(per_call_rows[0]['call_id'])}&ndash;{html.escape(per_call_rows[-1]['call_id'])}"
        if len(per_call_rows) >= 2
        else (html.escape(per_call_rows[0]["call_id"]) if per_call_rows else "Call IDs")
    )

    return f"""
    <section class="card">
      <div class="section-head">
        <div>
          <h2>Evaluation Against Ground Truth</h2>
          <p class="muted">{html.escape(eval_report['matching_criteria']['strict'])}</p>
        </div>
        <span class="pill pill-info">Empty-Call Specificity: {neg['specificity']:.0%} ({neg['total_empty_gold_calls'] - neg['false_alarm_calls']}/{neg['total_empty_gold_calls']})</span>
      </div>
      <div class="eval-grid">
        <div class="eval-box">
          <h3>Strict Match (Type + Person + Status + Date)</h3>
          {_meter("Precision", strict["precision"], "#0f766e")}
          {_meter("Recall", strict["recall"], "#0284c7")}
          {_meter("F1 Score", strict["f1"], "#2563eb")}
          <p class="muted small">TP={strict['tp']} &middot; FP={strict['fp']} &middot; FN={strict['fn']}</p>
          <p class="muted small" style="margin-top:4px;"><strong>TP:</strong> True Positive &middot; <strong>FP:</strong> False Positive &middot; <strong>FN:</strong> False Negative</p>
        </div>
        <div class="eval-box">
          <h3>Core Match (Type + Person + Status)</h3>
          {_meter("Precision", core["precision"], "#0f766e")}
          {_meter("Recall", core["recall"], "#0284c7")}
          {_meter("F1 Score", core["f1"], "#7c3aed")}
          <p class="muted small">Date exactness on core: {eval_report['date_accuracy_on_core_matches']:.0%} &middot; Review agreement: {eval_report['needs_review_agreement_on_core_matches']:.0%}</p>
        </div>
      </div>
      <h3 class="subhead">Per-Call Audit</h3>
      <div class="audit-grid">{''.join(call_badges)}</div>
      <p class="muted small" style="margin-top:8px;"><strong>{id_range}:</strong> Transcript / Call IDs &middot; <strong>FP:</strong> False Positive &middot; <strong>FN:</strong> False Negative</p>
    </section>
    """


def render_dashboard_html(
    client_events: dict[str, Any],
    eval_report: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
) -> str:
    """Build complete self-contained HTML dashboard string."""
    clients = client_events.get("clients", {})
    summary = client_events.get("summary", {})
    all_events: list[dict[str, Any]] = []
    empty_clients: list[dict[str, Any]] = []

    type_counts: Counter[str] = Counter()
    person_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()

    for client_id, cdata in sorted(clients.items()):
        c_events = cdata.get("events", [])
        if not c_events:
            empty_clients.append(
                {
                    "client_id": client_id,
                    "call_ids": cdata.get("call_ids", []),
                    "last_call_date": cdata.get("last_call_date", ""),
                }
            )
            continue
        for ev in c_events:
            enriched = dict(ev)
            enriched["client_id"] = client_id
            all_events.append(enriched)
            type_counts[ev["event_type"]] += 1
            person_counts[ev["person"]] += 1
            status_counts[ev["status"]] += 1

    timeline_svg = _build_timeline_svg(all_events)
    type_svg = _build_horizontal_bars_svg(
        type_counts,
        EVENT_TYPES,
        "#2563eb",
        "Events by type",
        highlight_categories=_HIGHLIGHT_EVENT_TYPES,
    )
    person_svg = _build_horizontal_bars_svg(
        person_counts, PERSON_TYPES, "#0f766e", "Events by person"
    )
    eval_panel_html = _build_eval_panel_html(eval_report)

    privacy_info = (telemetry or {}).get("privacy", {})
    total_privacy_actions = (
        int(privacy_info.get("pii_masked_in_inputs", 0))
        + int(privacy_info.get("output_quotes_sanitized", 0))
        + int(privacy_info.get("events_dropped_sensitive", 0))
    )
    strict_f1_display = (
        f"{eval_report['strict']['f1'] * 100:.1f}%"
        if eval_report
        else "N/A"
    )
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    embedded_events_json = _safe_json_for_script(all_events)
    empty_clients_chips = "".join(
        f'<span class="pill pill-muted">{html.escape(c["client_id"])} '
        f'({html.escape(", ".join(c["call_ids"]))})</span>'
        for c in empty_clients
    ) or '<span class="muted">None</span>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Client Life-Events Dashboard</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --border: #e2e8f0;
      --accent: #2563eb;
      --planned: #10b981;
      --tentative: #f59e0b;
      --completed: #64748b;
      --cancelled: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .container {{ max-width: 1220px; margin: 0 auto; padding: 24px 20px 48px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 12px; margin-bottom: 22px;
    }}
    h1 {{ margin: 0; font-size: 1.55rem; font-weight: 700; }}
    h2 {{ margin: 0 0 12px; font-size: 1.1rem; font-weight: 650; }}
    h3 {{ margin: 0 0 8px; font-size: 0.95rem; font-weight: 600; }}
    .muted {{ color: var(--muted); font-size: 0.9rem; margin: 0; }}
    .small {{ font-size: 0.82rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
      gap: 14px; margin-bottom: 20px;
    }}
    .kpi-card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 0.8rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 1.65rem; font-weight: 700; margin-top: 4px; }}
    .kpi-sub {{ font-size: 0.82rem; color: var(--muted); margin-top: 4px; }}
    .card {{
      background: var(--card); border: 1px solid var(--border);
      border-radius: 12px; padding: 20px; margin-bottom: 20px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .two-col {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 20px; margin-bottom: 20px;
    }}
    .two-col .card {{ margin-bottom: 0; }}
    .chart-wrap {{ overflow-x: auto; }}
    .chart-svg {{ width: 100%; height: auto; display: block; }}
    .axis-label {{ font-size: 11px; fill: #475569; }}
    .axis-label-highlight {{ fill: {_HIGHLIGHT_COLOR}; font-weight: 700; }}
    .bar-total {{ font-size: 11px; font-weight: 600; fill: #0f172a; }}
    .bar-total-highlight {{ fill: {_HIGHLIGHT_COLOR}; font-weight: 700; }}
    .event-highlight {{ color: {_HIGHLIGHT_COLOR}; font-weight: 700; }}
    .row-highlight {{ background: #fef2f2; }}
    .row-highlight td:first-child {{ box-shadow: inset 3px 0 0 {_HIGHLIGHT_COLOR}; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-bottom: 10px; font-size: 0.84rem; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 3px; display: inline-block; }}
    .section-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: flex-start; gap: 10px; margin-bottom: 14px;
    }}
    .eval-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px; margin-bottom: 16px;
    }}
    .eval-box {{
      border: 1px solid var(--border); border-radius: 10px; padding: 14px; background: #fcfcfd;
    }}
    .meter-row {{ margin-bottom: 10px; }}
    .meter-head {{ display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; }}
    .meter-track {{ height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
    .meter-fill {{ height: 100%; border-radius: 999px; }}
    .subhead {{ margin-top: 12px; margin-bottom: 8px; }}
    .audit-grid {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .audit-chip {{
      border-radius: 8px; padding: 6px 10px; font-size: 0.8rem;
      display: flex; flex-direction: column; min-width: 82px;
      border: 1px solid transparent;
    }}
    .badge-pass {{ background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }}
    .badge-warn {{ background: #fef2f2; border-color: #fecaca; color: #991b1b; }}
    .controls {{
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px;
    }}
    input[type="search"], select {{
      padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px;
      font-size: 0.88rem; background: #fff; color: var(--text);
    }}
    input[type="search"] {{ min-width: 240px; flex: 1; max-width: 360px; }}
    .filter-btn {{
      border: 1px solid #cbd5e1; background: #fff; color: var(--text);
      padding: 7px 12px; border-radius: 999px; font-size: 0.82rem; cursor: pointer;
    }}
    .filter-btn.active {{ background: var(--text); color: #fff; border-color: var(--text); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 11px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
    .pill {{
      display: inline-block; padding: 2px 9px; border-radius: 999px;
      font-size: 0.76rem; font-weight: 600; white-space: nowrap;
    }}
    .pill-planned {{ background: #d1fae5; color: #065f46; }}
    .pill-tentative {{ background: #fef3c7; color: #92400e; }}
    .pill-completed {{ background: #e2e8f0; color: #334155; }}
    .pill-cancelled {{ background: #fee2e2; color: #991b1b; }}
    .pill-review {{ background: #fff7ed; color: #c2410c; border: 1px solid #fdba74; }}
    .pill-ok {{ background: #f0fdf4; color: #166534; }}
    .pill-info {{ background: #eff6ff; color: #1d4ed8; }}
    .pill-muted {{ background: #f1f5f9; color: #475569; margin: 2px 4px 2px 0; }}
    .quote {{ font-style: italic; color: #334155; }}
    .history-note {{ font-size: 0.78rem; color: var(--muted); margin-top: 4px; }}
    .empty-chart {{ padding: 28px; text-align: center; color: var(--muted); }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Client Life-Events Intelligence Dashboard</h1>
        <p class="muted">Counsellor portfolio view aggregated chronologically across call transcripts &middot; Generated {html.escape(generated_at)}</p>
      </div>
      <span class="pill pill-ok">Privacy Guardrails Active &middot; Zero PII Stored</span>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Calls Processed</div>
        <div class="kpi-value">{summary.get("total_calls", 0)}</div>
        <div class="kpi-sub">{summary.get("total_clients", 0)} unique clients</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Current Client Events</div>
        <div class="kpi-value">{summary.get("total_current_events", len(all_events))}</div>
        <div class="kpi-sub">Planned: {status_counts.get("planned", 0)} &middot; Tentative: {status_counts.get("tentative", 0)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Needs Human Review</div>
        <div class="kpi-value">{summary.get("needs_review_count", 0)}</div>
        <div class="kpi-sub">Uncertain or imprecise dates</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Privacy Actions</div>
        <div class="kpi-value">{total_privacy_actions}</div>
        <div class="kpi-sub">PII (Personally Identifiable Information) / health scrubbed</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Strict Eval F1</div>
        <div class="kpi-value">{strict_f1_display}</div>
        <div class="kpi-sub">Exact type + person + status + date</div>
      </div>
    </section>

    <section class="card">
      <div class="section-head">
        <div>
          <h2>Counsellor Action Horizon (By Target Date &amp; Status)</h2>
          <p class="muted">Highlights upcoming liquidity/planning timelines vs completed and unscheduled events.</p>
        </div>
        <div class="legend">
          <span class="legend-item"><span class="dot" style="background:{_STATUS_COLORS['planned']}"></span>Planned</span>
          <span class="legend-item"><span class="dot" style="background:{_STATUS_COLORS['tentative']}"></span>Tentative</span>
          <span class="legend-item"><span class="dot" style="background:{_STATUS_COLORS['completed']}"></span>Completed</span>
          <span class="legend-item"><span class="dot" style="background:{_STATUS_COLORS['cancelled']}"></span>Cancelled</span>
        </div>
      </div>
      <div class="chart-wrap">{timeline_svg}</div>
    </section>

    <section class="two-col">
      <div class="card">
        <h2>Events by Category</h2>
        <p class="muted small" style="margin-bottom:8px;">Priority events highlighted in bold red: <strong style="color:{_HIGHLIGHT_COLOR};">Wedding</strong> &amp; <strong style="color:{_HIGHLIGHT_COLOR};">Birth</strong></p>
        <div class="chart-wrap">{type_svg}</div>
      </div>
      <div class="card">
        <h2>Events by Family Member</h2>
        <div class="chart-wrap">{person_svg}</div>
      </div>
    </section>

    {eval_panel_html}

    <section class="card">
      <div class="section-head">
        <div>
          <h2>Client Current-State Explorer (<code>client_events.json</code>)</h2>
          <p class="muted">Latest known state per client with multi-call history and verbatim turn evidence.</p>
        </div>
      </div>
      <div class="controls">
        <input id="searchBox" type="search" placeholder="Search client ID, quote, or call ID..." />
        <select id="typeFilter">
          <option value="all">All Event Types</option>
          {''.join(f'<option value="{et}">{html.escape(et.replace("_", " ").title())}</option>' for et in EVENT_TYPES)}
        </select>
        <button class="filter-btn active" data-filter="all">All</button>
        <button class="filter-btn" data-filter="review">Needs Review</button>
        <button class="filter-btn" data-filter="planned">Planned</button>
        <button class="filter-btn" data-filter="tentative">Tentative</button>
        <button class="filter-btn" data-filter="completed">Completed</button>
        <button class="filter-btn" data-filter="cancelled">Cancelled</button>
      </div>
      <div class="chart-wrap">
        <table>
          <thead>
            <tr>
              <th>Client</th>
              <th>Event &amp; Person</th>
              <th>Status</th>
              <th>Target Date</th>
              <th>Review</th>
              <th>Call Lineage &amp; Evidence</th>
            </tr>
          </thead>
          <tbody id="eventsBody"></tbody>
        </table>
      </div>
      <div style="margin-top: 16px;">
        <span class="muted small">Clients evaluated with 0 qualifying events: </span>
        {empty_clients_chips}
      </div>
    </section>
  </div>

  <script>
    const EVENTS = {embedded_events_json};
    let activeFilter = "all";
    const bodyEl = document.getElementById("eventsBody");
    const searchEl = document.getElementById("searchBox");
    const typeEl = document.getElementById("typeFilter");

    function esc(str) {{
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    function renderRows() {{
      const q = searchEl.value.trim().toLowerCase();
      const etFilter = typeEl.value;
      const rows = EVENTS.filter(ev => {{
        if (activeFilter === "review" && !ev.needs_review) return false;
        if (["planned", "tentative", "completed", "cancelled"].includes(activeFilter) && ev.status !== activeFilter) return false;
        if (etFilter !== "all" && ev.event_type !== etFilter) return false;
        if (q) {{
          const hay = [
            ev.client_id, ev.event_type, ev.person, ev.status,
            ev.event_date || "", ev.evidence_quote, (ev.source_calls || []).join(" ")
          ].join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      if (!rows.length) {{
        bodyEl.innerHTML = '<tr><td colspan="6" class="muted" style="text-align:center;padding:22px;">No matching events found.</td></tr>';
        return;
      }}

      bodyEl.innerHTML = rows.map(ev => {{
        const lineage = (ev.source_calls || [ev.last_call_id]).join(" &rarr; ");
        const hist = (ev.history || []).map(h =>
          `Prior (${{esc(h.call_id)}}): ${{esc(h.status)}} ${{esc(h.event_date || "no date")}}`
        ).join(" | ");
        const reviewPill = ev.needs_review
          ? '<span class="pill pill-review">Needs Review</span>'
          : '<span class="pill pill-ok">Verified</span>';
        const isPriorityEvent = ev.event_type === "wedding" || ev.event_type === "birth";
        const eventClass = isPriorityEvent ? "event-highlight" : "";
        const rowClass = isPriorityEvent ? "row-highlight" : "";
        return `<tr class="${{rowClass}}">
          <td><strong>${{esc(ev.client_id)}}</strong><div class="history-note">${{esc(ev.last_call_date)}}</div></td>
          <td><strong class="${{eventClass}}">${{esc(ev.event_type.replace(/_/g, " "))}}</strong><div class="history-note">Person: ${{esc(ev.person)}}</div></td>
          <td><span class="pill pill-${{esc(ev.status)}}">${{esc(ev.status)}}</span></td>
          <td>${{esc(ev.event_date || "Unspecified")}}</td>
          <td>${{reviewPill}}</td>
          <td>
            <div class="quote">"${{esc(ev.evidence_quote)}}"</div>
            <div class="history-note">Calls: ${{lineage}} &middot; Turns: [${{esc((ev.evidence_turns || []).join(", "))}}]</div>
            ${{hist ? `<div class="history-note">${{esc(hist)}}</div>` : ""}}
          </td>
        </tr>`;
      }}).join("");
    }}

    document.querySelectorAll(".filter-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        document.querySelectorAll(".filter-btn").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeFilter = btn.dataset.filter;
        renderRows();
      }});
    }});
    searchEl.addEventListener("input", renderRows);
    typeEl.addEventListener("change", renderRows);
    renderRows();
  </script>
</body>
</html>
"""


def write_dashboard_html(
    client_events: dict[str, Any],
    path: str | Path,
    eval_report: dict[str, Any] | None = None,
    telemetry: dict[str, Any] | None = None,
) -> None:
    """Write the self-contained dashboard HTML file in UTF-8."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    content = render_dashboard_html(
        client_events=client_events,
        eval_report=eval_report,
        telemetry=telemetry,
    )
    file_path.write_text(content, encoding="utf-8", newline="\n")
