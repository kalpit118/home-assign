# Life Events from Hinglish Call Transcripts

Extracts family life events from Hindi–English investment-counsellor transcripts, repairs malformed LLM replies, blocks PII/health leaks, aggregates client timelines (`client_events.json`), evaluates Precision/Recall (`evaluate.py`), and renders an offline interactive dashboard (`dashboard.html`).

**Live Dashboard:** [https://kalpit118.github.io/home-assign/dashboard.html](https://kalpit118.github.io/home-assign/dashboard.html)

[![Client Life-Events Intelligence Dashboard](assets/dashboard-preview.png)](https://kalpit118.github.io/home-assign/dashboard.html)

## Quickstart

```bash
pip install httpx pydantic python-dotenv
copy .env.example .env          # or: cp .env.example .env (macOS/Linux); set GEMINI_API_KEY (never commit .env)
python run_pipeline.py transcripts.jsonl
python run_pipeline.py transcripts.jsonl --serve   # open dashboard.html locally
python -m unittest discover -s tests -v          # offline unit tests (16 tests)
```

---

## 1. Main Choices & What Didn't Work

### Main Choices
- **Schema-constrained Gemini (`gemini-3.5-flash-lite`, `temperature=0.0`):** Handles mixed Romanized Hinglish (`T01`–`T12`), Devanagari (`T07`), and ASR typos (`T10` *"bety ki saadi ... twenty too november"*) with native `responseSchema` JSON output.
- **Validation & Repair Loop (`src/schema.py`, `src/extractor.py`):** Validates every reply with Pydantic v2 plus verbatim turn-grounding checks. Bad JSON, invalid dates (`2026-13`), or paraphrased quotes trigger up to 2 targeted repair prompts before safely falling back to `events: []`.
- **Two-Layer Privacy Guardrail (`src/privacy.py`):** Masks PAN, Aadhaar, emails, and phones (`T12`) *before* calling the LLM, strips health clauses (*"bypass surgery"*) from `evidence_quote` *after* inference (without breaking education phrases like *"medical college"*), and logs only metadata/counters.
- **Chronological Client Merger (`src/aggregator.py`):** Sorts calls per `client_id` by `(call_date, call_id)` so `CL-01` (`T01` Dec planned → `T09` Dec cancelled + Feb planned) resolves to `2027-02 (planned)` with full `history`, while keeping past `completed` milestones (`T11`).
- **Labels, Evaluation & Dashboard (`labels.jsonl`, `evaluate.py`, `src/dashboard.py`):**
  - `T03` (*"abhi kahan ... 2-3 saal baad dekhenge"*) is labeled `[]` to avoid false-alarm congratulations; `T05` (*"Wife bol rahi hai ghar dekhte hain"*) is `tentative` + `needs_review: true`; `T12` (*"agle saal Diwali"*) is `2027` + `needs_review: true`.
  - Uses **1-to-1 per-call matching** on Strict (`type + person + status + date`) and Core (`type + person + status`) metrics.
  - **Measured result:** **84.62% Precision | 100.00% Recall | 91.67% F1** (`TP=11, FP=2, FN=0`), `3/4` empty calls clean, `100%` `needs_review` agreement, `2` input PII scrubs, `0` leaks, `0` fallbacks.
  - Generates a zero-dependency `dashboard.html` highlighting **Wedding** and **Birth** events in **bold red**.

### What I Tried That Didn't Work
- **Regex / keyword heuristics:** Rejected immediately-they fail on idioms (`T06` *"fund se meri shaadi ho gayi"*), counsellor corrections (`T08` *beti* vs *bhanji*), and multi-turn dates (`T04`, `T05`).
- **`gemini-2.5-flash` default:** Returned HTTP `404` (deprecated for new keys), and initial generic error handling hid the reason-switched default to `gemini-3.5-flash-lite`, surfaced safe API error messages, and added fail-fast exit when 100% of calls fail.
- **Over-broad PII & health regexes:** A generic ID pattern masked normal prose (`"PAN confirm"`), and `"stroke"` triggered a false-positive health alert on SVG `stroke=` attributes-fixed by requiring at least one digit in labeled IDs and matching `"brain stroke"` / `"heart stroke"`.
- **Implicit household attribution (`T05`):** Without a rule, the model alternated between `self` and `spouse` for `home_purchase` (*"Wife bol rahi hai ghar dekhte hain"*)-fixed by adding a clear household-event rule to `src/prompts.py`.

---

## 2. Errors the Pipeline Still Makes (or Will Make on New Calls)

1. **Speculative hedging & job-status false positives (`T03`, observed):** In the latest run, the model misread *"abhi toh woh naukri mein settle ho raha hai"* (settling into a current job) as `job_change` (`FP`) and *"Do-teen saal baad dekhenge, woh bhi agar woh maane toh"* as a `tentative` wedding (`FP`). Lightweight models still over-extract vague Hinglish life chatter.
2. **Imprecise festival / lunar dates (`T12` "agle saal Diwali"):** Without a calendar lookup, models vary between outputting year-only (`"2027"`) and guessing a month (`"2027-10"` / `"2027-11"`), causing Strict date mismatches.
3. **Multiple events for the same `(event_type, person)`:** Keying `client_events.json` by `(event_type, person)` works for one daughter (`CL-01`), but two daughters' weddings or two separate home purchases across calls would collide and overwrite the earlier active record.
4. **Heavy ASR corruption in noisy long calls:** Severe phonetic errors or missing speaker labels can break verbatim substring checks or blur counsellor suggestions with client plans.

---

## 3. Running on 5,000 Real Calls

- **Cost (Gemini 3.5 Flash-Lite - `$0.30 / 1M` input, `$2.50 / 1M` output incl. thinking tokens):**
  Real 10–15 min calls are much longer than the 6-turn samples. Assuming ~`3,500` input tokens and ~`500` output tokens per call, plus `10%` retry/repair overhead:
  - Input: `5,000 × 3,500 × 1.10 = 19.25M` tokens × `$0.30 / 1M` = **$5.78**
  - Output: `5,000 × 500 × 1.10 = 2.75M` tokens × `$2.50 / 1M` = **$6.88**
  - **Total: ~$12.66** (Standard Tier) or **~$6.33** (Gemini Batch API 50% discount), plus prompt caching (`$0.03 / 1M` reads) on the system prompt.
- **Failures & retries:** Use bounded `asyncio` workers with rate-limit throttling, exponential backoff + jitter on `429`/`5xx`, per-`call_id` append-only checkpointing for idempotent resume, and a dead-letter queue for calls failing after `max_repairs`.
- **Client privacy:** Run inference on a zero-data-retention VPC endpoint (e.g., Vertex AI `asia-south1`) or VPC-hosted model; mask PII/names deterministically *before* inference; never log raw transcript text.
- **What a person should check:** Route all `needs_review: true` events, all `tentative` or `cancelled` alerts (before a counsellor acts/congratulates), any post-filter quote redactions, and any schema-fallback calls into a human review queue.

---

## 4. What I Would Do Next With Another Week

1. Add a deterministic Indian festival/lunar date resolver (`Diwali`, `Holi`, `Akshaya Tritiya` → `YYYY-MM` + `needs_review: true`).
2. Add sub-event descriptors (e.g., `"elder daughter"`, `"Baner flat"`) in `client_events.json` to avoid collisions on repeated `(event_type, person)` roles.
3. Expand `labels.jsonl` to 75–100 longer anonymized transcripts and tighten `T03`-style negative few-shot guards.
4. Upgrade `run_pipeline.py` to `asyncio` concurrency with checkpoint resume and dead-letter export.

