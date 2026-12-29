"""
Lightweight LLM interpretation layer for the Macro Dashboard.
Uses compact signal payload + news headlines only. Strict token limits and caching.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

import config
from models.number_check import unsupported_numbers
from models.scenario_facts import fallback_text

# Model: Claude Opus 5.5 — the interpretation is judgment-heavy (connecting a dozen signals with headlines),
# and the result is cached per report date + signal set, so it runs only a few times a day (~2-3 cents a call).
# Override with CLAUDE_MODEL (env, .env or Streamlit Secrets).
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
# Tried in order if the chosen model ID has been retired (404).
_MODEL_FALLBACKS = ("claude-sonnet-5-5",)
# Effort (thinking depth): "medium" is plenty for a short summary. Sent only to models that accept it.
EFFORT = "medium"
_EFFORT_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-haiku-5-5"}
# Server-side refusal fallback: if a safety classifier declines, Anthropic re-runs the request on its
# recommended model for that refusal category instead of returning the refusal.
_SERVER_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
_SERVER_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Thinking is always on with Opus 5.5 and counts toward max_tokens; you pay only for tokens actually used.
MAX_OUTPUT_TOKENS = 16000

SUMMARY_FIELDS = (
    "executive_summary", "what_changed", "what_to_watch",
    "drivers_paragraph", "chart_insights", "asset_implications",
)
# The emailed brief: interpretation first, no restating of the table
BRIEF_FIELDS = (
    "what_changed", "what_it_means", "what_did_not_change", "what_to_watch",
    "drivers_paragraph", "headlines_used", "asset_implications",
)

# The Scenarios tab's explanation: its own request, so its numbers can be checked and retried without redoing the rest
SCENARIO_FIELDS = ("scenario_read",)


def _schema(fields: tuple[str, ...]) -> dict[str, Any]:
    """Structured output: the response is guaranteed to be JSON with exactly these string fields."""
    return {
        "type": "object",
        "properties": {field: {"type": "string"} for field in fields},
        "required": list(fields),
        "additionalProperties": False,
    }


def claude_api_key() -> str:
    """Anthropic key from env/.env/Streamlit Secrets: CLAUDE_API_KEY, else ANTHROPIC_API_KEY ('' if unset)."""
    return config.get_secret("CLAUDE_API_KEY") or config.get_secret("ANTHROPIC_API_KEY")


def _create(client, model: str, prompt: str, fields: tuple[str, ...]):
    """One Messages API call with the options this model supports."""
    output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": _schema(fields)}}
    if model in _EFFORT_MODELS:
        output_config["effort"] = EFFORT
    request = dict(
        model=model,
        max_tokens=MAX_OUTPUT_TOKENS,
        output_config=output_config,
        messages=[{"role": "user", "content": prompt}],
    )
    if model in _SERVER_FALLBACK_MODELS:
        return client.beta.messages.create(betas=[_SERVER_FALLBACK_BETA], fallbacks="default", **request)
    return client.messages.create(**request)

# Cache: key by (report_date, hash(signals + headlines))
def _cache_key(signals: dict, news: list) -> str:
    raw = json.dumps({"s": signals, "n": [a.get("title", "") for a in news]}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def build_macro_signal_payload(
    *,
    macro_risk_score: float | None = None,
    macro_risk_zone: str | None = None,
    liquidity_yoy: float | None = None,
    liquidity_trend: str | None = None,
    yield_curve_spread: float | None = None,
    yield_curve_state: str | None = None,
    yield_curve_momentum: float | None = None,
    credit_spread: float | None = None,
    credit_stress_state: str | None = None,
    financial_conditions: str | None = None,
    spx_regime_zone: str | None = None,
    btc_price: float | None = None,
    btc_zone: str | None = None,
    oil_price: float | None = None,
    oil_roc_1y: float | None = None,
    deficit_pct_gdp: float | None = None,
    debt_to_gdp: float | None = None,
    interest_burden_pct: float | None = None,
    readings: dict[str, str] | None = None,
    changes: list[dict[str, Any]] | None = None,
    changes_since: str | None = None,
) -> dict[str, Any]:
    """Build a compact payload for the LLM. Only numbers and short labels.

    readings: extra current values already formatted for display, e.g. {"Sahm Rule": "0.27", "VIX": "17.0"}.
    changes / changes_since: output of changes_for_prompt() — what actually moved since a reference date.
    """
    payload: dict[str, Any] = {}
    if macro_risk_score is not None:
        payload["macro_risk_score"] = round(macro_risk_score, 0)
    if macro_risk_zone:
        payload["macro_risk_zone"] = macro_risk_zone
    if liquidity_yoy is not None:
        payload["liquidity_yoy"] = round(liquidity_yoy, 1)
    if liquidity_trend:
        payload["liquidity_trend"] = liquidity_trend
    if yield_curve_spread is not None:
        payload["yield_curve_spread"] = round(yield_curve_spread, 2)
    if yield_curve_state:
        payload["yield_curve_state"] = yield_curve_state
    if yield_curve_momentum is not None:
        payload["yield_curve_momentum"] = round(yield_curve_momentum, 2)
    if credit_spread is not None:
        payload["credit_spread"] = round(credit_spread, 1)
    if credit_stress_state:
        payload["credit_stress_state"] = credit_stress_state
    if financial_conditions:
        payload["financial_conditions"] = financial_conditions
    if spx_regime_zone:
        payload["spx_regime_zone"] = spx_regime_zone
    if btc_price is not None:
        payload["btc_price"] = round(btc_price, 0)
    if btc_zone:
        payload["btc_zone"] = btc_zone
    if oil_price is not None:
        payload["oil_price"] = round(oil_price, 1)
    if oil_roc_1y is not None:
        payload["oil_roc_1y"] = round(oil_roc_1y, 1)
    if deficit_pct_gdp is not None:
        payload["deficit_pct_gdp"] = round(deficit_pct_gdp, 1)
    if debt_to_gdp is not None:
        payload["debt_to_gdp"] = round(debt_to_gdp, 1)
    if interest_burden_pct is not None:
        payload["interest_burden_pct"] = round(interest_burden_pct, 1)
    if readings:
        payload["readings"] = readings
    if changes_since:
        payload["changes_since"] = changes_since
        payload["changes"] = changes or []
    return payload


def changes_for_prompt(changes: list, limit: int = 8) -> list[dict[str, Any]]:
    """Compact form of models.signals.SignalChange list (largest unusual moves first) for the LLM."""
    out = []
    for c in changes[:limit]:
        item = {"signal": c.label, "now": c.now_text, "change": c.delta_text}
        if c.zscore is not None:
            item["size_vs_typical"] = "large" if abs(c.zscore) >= 2 else "notable" if abs(c.zscore) >= 1 else "normal"
        if c.worse is not None:
            item["direction"] = "riskier" if c.worse else "safer"
        out.append(item)
    return out


def _read_cache(report_date: str, key: str) -> dict | None:
    path = config.CACHE_DIR / "ai_summary" / f"{report_date}_{key}.json"
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _write_cache(report_date: str, key: str, data: dict) -> None:
    out_dir = config.CACHE_DIR / "ai_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{report_date}_{key}.json"
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=0)
    except Exception:
        pass


def generate_ai_summary(
    signals: dict[str, Any],
    news_items: list[dict[str, str]],
    report_date: str | None = None,
    *,
    force_refresh: bool = False,
) -> dict[str, str] | None:
    """
    Generate executive summary, what changed, what to watch, and optional drivers paragraph.
    Uses a single low-cost LLM call. Cached by (report_date, content hash).
    Returns None if no API key or on error.
    """
    # Build compact prompt; changes get their own section so "what changed" is grounded in real moves
    current = {k: v for k, v in signals.items() if k not in ("changes", "changes_since")}
    signals_str = json.dumps(current, indent=0)
    if signals.get("changes_since"):
        changes_str = (f"Since {signals['changes_since']} (largest moves relative to normal first):\n"
                       + json.dumps(signals.get("changes") or [], indent=0))
    else:
        changes_str = "Not provided."
    news_str = _news_text(news_items)
    prompt = f"""You are a calm macro research assistant. Based ONLY on the following compact macro signals and headlines, write a brief interpretation. No hype, no dramatic certainty, plain English (10th-grade level). Do not make up numbers.

MACRO SIGNALS (current readings):
{signals_str}

CHANGES (computed from the data):
{changes_str}

RECENT HEADLINES:
{news_str}

Respond with JSON containing these fields:
{{
  "executive_summary": "3-6 bullet points, max 120 words total. One line per point.",
  "what_changed": "2-4 sentences on what moved, using ONLY the CHANGES section (say the reference date; lead with 'large' moves). If CHANGES is empty or not provided, say that no major signals moved. Max 80 words.",
  "what_to_watch": "2-3 sentences on what to watch next, max 60 words.",
  "drivers_paragraph": "One short paragraph linking headlines to chart signals when relevant, or empty string if not useful.",
  "chart_insights": "3-5 short bullet points: what the key charts (liquidity and net liquidity, macro risk, yield curve 10Y-3M and 10Y-2Y, credit spreads, financial conditions, labor incl. the Sahm rule, rotation) say about today's economy. Reference specific signals from the payload. Max 150 words total.",
  "asset_implications": "One short paragraph (2-4 sentences): Given current conditions, what asset class tilts or pivots might be worth considering? Phrase as thoughtful interpretation, e.g. 'Due to [X], one might consider tilting toward [Y].' Reference specific signals. Not investment advice. Max 100 words."
}}"""
    return _generate(prompt, SUMMARY_FIELDS, report_date, _cache_key(signals, news_items), force_refresh)


def generate_brief_interpretation(
    readings: dict[str, Any],
    news_items: list[dict[str, str]],
    report_date: str,
    *,
    force_refresh: bool = False,
) -> dict[str, str] | None:
    """The emailed brief's lead: what changed since the last edition, what it means, what did not change.
    `readings` holds "since", "moved", "new_reading_same_value", "no_new_data", "macro_risk", "rate_outlook", "watchlist".
    Returns None without an API key, {"_error": ...} on failure."""
    prompt = f"""You are a calm macro research assistant writing the opening of a short market brief that comes out three times a week. The reader wants interpretation, not numbers: a full table follows your text, so use a number only where the point needs it. Based ONLY on the data and headlines below. No hype, no dramatic certainty, plain English (10th-grade level); explain any jargon in a few words. Do not make up numbers.

DATA ("moved" = changed since the last edition on {readings.get('since')}, most unusual first; "size_vs_typical" compares the move with that series' normal move; "new_reading_same_value" = a fresh reading that repeated the last value; "no_new_data" = nothing published since the last edition; "could_not_load" = missing today because of a download problem, so say nothing about it; "watchlist" = prices the reader follows, where "flagged" are the unusual ones; "strengths_and_weaknesses" = three-month moves in parts of the stock market, and "fed_plans" = the Fed's own latest decision and projections, both printed in full right after your text):
{json.dumps(readings, indent=0)}

RECENT HEADLINES:
{_news_text(news_items)}

RULE FOR OLD DATA, in every field: never imply a fresh reading for anything in "no_new_data". Do not say it "stayed", "held", "remained" or "is steady", because nobody has measured it since. Either leave it out or give its date, for example "claims were 181K in the week ended Dec 19, with no new reading since". Leaving it out is usually best.

RULE FOR "strengths_and_weaknesses" AND "fed_plans": they are background, not news since the last edition, so keep them out of "what_changed" and "what_did_not_change". Elsewhere, use them only to connect or question the moves, without repeating their numbers. Past strength does not predict future strength, so never present it as a forecast.

Respond with JSON containing these fields:
{{
  "what_changed": "2-3 sentences on what moved since the last edition, using ONLY 'moved'. Lead with 'large' and 'notable' moves and skip 'small' ones. If nothing was large or notable, say it was a quiet stretch. Max 70 words.",
  "what_it_means": "2-4 sentences connecting the moves: what story they tell together, whether they agree or conflict, and whether they change the overall risk picture. If they do not, say so plainly. Max 90 words.",
  "what_did_not_change": "1-2 sentences on what held steady and why that matters, drawn from 'new_reading_same_value' and small moves in 'moved'. Max 45 words.",
  "what_to_watch": "1-2 sentences on what would change this view next. Max 45 words.",
  "drivers_paragraph": "1-2 sentences linking headlines to the moves, or an empty string if they do not clearly connect. Max 50 words.",
  "headlines_used": "The numbers of the headlines you referred to anywhere above, comma-separated, e.g. '1, 3'. Empty string if none.",
  "asset_implications": "1-3 sentences on what conditions mean for broad asset classes and for any 'flagged' watchlist price. General interpretation, not investment advice; do not tell the reader to buy or sell. Max 70 words."
}}"""
    return _generate(prompt, BRIEF_FIELDS, report_date, _cache_key(readings, news_items), force_refresh)


def generate_scenario_read(facts: dict[str, Any], report_date: str | None = None) -> tuple[str, bool]:
    """(explanation of the Scenarios tab, True if the AI wrote it). Every number in the AI's text must be in `facts`; if one isn't, it gets
    one more try, then text written by rule is used. `facts` comes from models.scenario_facts and never includes the owner's own positions."""
    prompt = f"""You are a calm macro research assistant explaining a dashboard page to its owner. Based ONLY on the data below, explain in plain English (10th-grade level) what the numbers mean together. No hype, no dramatic certainty.

DATA:
{json.dumps(facts, indent=0)}

RULES:
- Use only numbers that appear in the data, written as digits. You may round them. Do not add, subtract, average or combine them, and do not give any new probability, in digits or in words.
- Name the single biggest uncertainty.
- Do not tell the reader to buy, sell, hedge or change any position. Anything in "gaps" is a tracking experiment: if you mention it, say it is unproven.
- The basket is a made-up reference mix, not the reader's own positions. Scenarios are assumptions, not forecasts.
- If "beat_simple_rules_in_backtest" is false for some odds, or the model did not beat every simple rule, do not lean on them.

Respond with JSON: {{"scenario_read": "One or two short paragraphs, max 150 words, no headings or lists."}}"""
    note = ""
    for _ in range(2):
        asked = prompt + note
        key = hashlib.sha256(asked.encode()).hexdigest()[:16]
        reply = _generate(asked, SCENARIO_FIELDS, report_date, key, False) or {}
        text = reply.get("scenario_read", "")
        if not text:
            break
        wrong = unsupported_numbers(text.replace("S&P 500", "stocks"), facts)
        if not wrong:
            return text, True
        note = f"\n\nAn earlier answer used figures that are not in the data: {', '.join(wrong)}. Write it again without them."
    return fallback_text(facts), False


def _news_text(news_items: list[dict[str, str]]) -> str:
    return "".join(f"{i}. [{a.get('source', '')}] {a.get('title', '')}\n   {a.get('summary', '')}\n"
                   for i, a in enumerate(news_items[:5], 1))


def _generate(prompt: str, fields: tuple[str, ...], report_date: str | None, key: str,
              force_refresh: bool) -> dict[str, str] | None:
    """Cached model call returning {field: text}. None without an API key, {"_error": ...} on failure."""
    report_date = report_date or date.today().isoformat()
    if not force_refresh:
        cached = _read_cache(report_date, key)
        if cached:
            return cached
    api_key = claude_api_key()
    if not api_key:
        return None
    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        primary = (config.get_secret("CLAUDE_MODEL") or DEFAULT_CLAUDE_MODEL).strip()
        models_to_try = [primary] + [m for m in (DEFAULT_CLAUDE_MODEL, *_MODEL_FALLBACKS) if m != primary]

        msg = None
        for model in models_to_try:
            try:
                msg = _create(client, model, prompt, fields)
                break
            except anthropic.NotFoundError:
                continue  # retired / unknown model ID: try the next one
        if msg is None:
            return {"_error": f"None of these Claude models are available: {', '.join(models_to_try)}"}
        if msg.stop_reason == "refusal":
            return {"_error": "Claude declined this request (safety classifier), even after fallback."}
        if msg.stop_reason == "max_tokens":
            return {"_error": "Claude's response was cut off (max_tokens). Try again or lower the effort."}
        # Thinking blocks come first with current models; the answer is the text block.
        content = next((b.text for b in msg.content if b.type == "text"), "").strip()
        if not content:
            return {"_error": "No response text from Claude"}
        data = json.loads(content)

        def _to_str(v: Any) -> str:
            if v is None:
                return ""
            if isinstance(v, str):
                return v.strip()
            if isinstance(v, list):
                return "\n".join(str(x).strip() for x in v if str(x).strip()).strip()
            return str(v).strip()

        out = {field: _to_str(data.get(field)) for field in fields}
        _write_cache(report_date, key, out)
        return out
    except Exception as e:
        return {"_error": str(e)}


def ai_summary_available() -> bool:
    """True if CLAUDE_API_KEY (or ANTHROPIC_API_KEY) is set."""
    return bool(claude_api_key())
