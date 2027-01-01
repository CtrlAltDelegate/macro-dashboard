import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

import ai_summary
import config
from models import Signal, collect_signals, last_issue_date, signal_changes


# ---------- reference date

@pytest.mark.parametrize("today,expected", [
    ("2026-10-14", "2026-10-13"),  # Wed → Tue
    ("2026-10-13", "2026-10-09"),  # Tue → previous Fri (strictly before today)
    ("2026-10-17", "2026-10-16"),  # Sat → Fri
    ("2026-10-12", "2026-10-09"),  # Mon → Fri
])
def test_last_issue_date(today, expected):
    assert last_issue_date(pd.Timestamp(today)) == pd.Timestamp(expected)


# ---------- changes

def _daily(values, start="2024-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def test_signal_changes_units_direction_and_ranking():
    rng = np.random.default_rng(1)
    calm = _daily(4 + rng.normal(0, 0.01, 400).cumsum() * 0.1)            # HY OAS-like, in %
    jumpy = calm.copy()
    jumpy.iloc[-3:] += 0.5                                                  # +50bp shock in the last 3 days
    spx = _daily(4000 * np.exp(rng.normal(0.0005, 0.01, 400).cumsum()))  # random walk, like real prices
    since = calm.index[-6]
    changes = signal_changes([
        Signal("Calm spread", calm, "%", True),
        Signal("Shocked spread", jumpy, "%", True),
        Signal("S&P 500", spx, "pct", False, "{:,.0f}"),
    ], since)
    assert changes[0].label == "Shocked spread"                 # most unusual move first
    shocked = changes[0]
    assert shocked.delta_text.endswith("bp") and shocked.delta > 40
    assert shocked.worse is True and abs(shocked.zscore) > 2
    spx_change = next(c for c in changes if c.label == "S&P 500")
    assert spx_change.delta_text.endswith("%")
    assert spx_change.worse is (spx_change.delta < 0)  # falling stocks = riskier


def test_steady_trend_does_not_produce_huge_scores():
    trend = _daily(np.linspace(-8.0, 6.0, 1500))   # constant daily drift (~1bp/day): std of moves ~ 0
    flat_then_step = _daily(np.r_[np.full(1495, 5.33), np.full(5, 5.08)])  # policy rate: long flat, then a cut
    trend_move = signal_changes([Signal("Trend", trend, "%", False)], trend.index[-4])[0]
    assert 0.5 < abs(trend_move.zscore) < 2          # a normal-size move for this series (std-based scoring gave ~1e12)
    cut = signal_changes([Signal("Policy rate", flat_then_step, "%", None)], flat_then_step.index[-8])[0]
    assert cut.delta == pytest.approx(-25) and abs(cut.zscore) > 5   # a genuine surprise


def test_signal_without_new_data_is_skipped():
    monthly = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-08-01", "2026-09-01"]))
    assert signal_changes([Signal("CPI", monthly, "%", True)], pd.Timestamp("2026-09-15")) == []


def test_changes_use_publication_dates_not_observation_dates():
    since = pd.Timestamp("2026-12-16")                                     # Wed edition, read on Fri Dec 18
    claims = pd.Series(np.arange(60.0) + 200, index=pd.date_range(end="2026-12-12", periods=60, freq="W-SAT"))
    got = signal_changes([Signal("Jobless Claims", claims, "k", True, "{:,.0f}K", 5)], since)
    assert [c.delta_text for c in got] == ["+1K"]                          # released Thu Dec 17
    cpi = pd.Series(np.linspace(2, 3, 30), index=pd.date_range(end="2026-11-01", periods=30, freq="MS"))
    sig = Signal("CPI YoY", cpi, "%", True, "{:.1f}%", 42)
    assert signal_changes([sig], pd.Timestamp("2026-12-11")) != []         # out mid-December
    assert signal_changes([sig], since) == []                              # already known by the 16th
    yields = _daily(np.linspace(4, 5, 200), "2026-03-16")[:"2026-12-18"]   # Friday's close, Monday's brief
    assert signal_changes([Signal("10Y", yields, "%", None, lag_days=1)], yields.index[-1]) != []


def test_seen_values_override_the_estimate():
    s = _daily(np.linspace(1, 2, 100))
    sig = Signal("X", s, "pts", True, lag_days=1)
    seen = {"X": {"as_of": s.index[-1].date().isoformat(), "value": 2.0}}
    assert signal_changes([sig], s.index[-1], seen) == []
    seen["X"] = {"as_of": s.index[-5].date().isoformat(), "value": 1.5}
    assert signal_changes([sig], s.index[-1], seen)[0].delta == pytest.approx(0.5)


def test_collect_signals_from_fake_fred(fake_fred):
    import data.fred_data as fd
    from models import compute_risk_model, warmup_start
    start = "2021-10-14"
    risk_full = fd.fetch_macro_risk_data(warmup_start(start))
    _, thermo = compute_risk_model(risk_full, start)
    signals = collect_signals(
        val_df=fd.fetch_valuation_data(start), risk_full=risk_full, yield_df=fd.fetch_yield_curve_data(start),
        liquidity_full=fd.fetch_liquidity_data("2020-10-14"), model_inputs=fd.fetch_model_input_series(start), thermo=thermo,
    )
    labels = {s.label for s in signals}
    assert {"Market Risk Level", "Net Liquidity", "10Y – 2Y", "Sahm Rule", "IG OAS", "VIX", "CPI YoY"} <= labels
    since = pd.Timestamp.today().normalize() - pd.Timedelta(days=30)
    changes = signal_changes(signals, since)
    # Not as_of > since: a monthly or quarterly reading is dated at the start of its period but published later
    assert changes and all(c.then_as_of <= since and c.as_of > c.then_as_of for c in changes)


# ---------- AI payload / prompt

class _FakeAnthropic:
    """Stands in for the anthropic module (same shape as SDK 1.x): records each request and replies with a
    thinking block then a JSON text block. Models in `missing` raise NotFoundError, like a retired model ID;
    `stop_reason` can be set to simulate a refusal."""

    def __init__(self, reply: dict):
        self.requests, self.reply, self.missing, self.stop_reason = [], reply, (), "end_turn"
        fake = self

        class NotFoundError(Exception):
            pass

        class Messages:
            def __init__(self, path):
                self.path = path

            def create(self, **kw):
                fake.requests.append({"path": self.path, **kw})
                if kw["model"] in fake.missing:
                    raise NotFoundError(f"model: {kw['model']}")
                content = [types.SimpleNamespace(type="thinking", thinking=""),
                           types.SimpleNamespace(type="text", text=json.dumps(fake.reply))]
                return types.SimpleNamespace(content=content, stop_reason=fake.stop_reason)

        self.module = types.ModuleType("anthropic")
        self.module.NotFoundError = NotFoundError
        self.module.Anthropic = lambda api_key=None: types.SimpleNamespace(
            messages=Messages("messages"), beta=types.SimpleNamespace(messages=Messages("beta.messages")))


@pytest.fixture
def fake_claude(monkeypatch, tmp_path):
    fake = _FakeAnthropic({"executive_summary": "- ok", "what_changed": "HY spreads widened.",
                           "what_to_watch": "", "drivers_paragraph": "", "chart_insights": "", "asset_implications": ""})
    monkeypatch.setitem(sys.modules, "anthropic", fake.module)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    secrets = {"CLAUDE_API_KEY": "test-key"}
    monkeypatch.setattr(config, "get_secret", lambda name: secrets.get(name, ""))
    fake.secrets = secrets
    return fake


def test_ai_prompt_grounds_what_changed_in_computed_changes(fake_claude):
    shocked = Signal("HY OAS", _daily(np.r_[np.full(395, 4.0), np.full(5, 4.6)]), "%", True)
    moves = signal_changes([shocked], shocked.series.index[-8])
    payload = ai_summary.build_macro_signal_payload(
        macro_risk_score=55, readings={"Sahm Rule": "0.27"},
        changes=ai_summary.changes_for_prompt(moves), changes_since="2025-07-01",
    )
    out = ai_summary.generate_ai_summary(payload, [], "2026-10-15")
    assert out["what_changed"] == "HY spreads widened."           # read from the text block, not content[0]
    prompt = fake_claude.requests[0]["messages"][0]["content"]
    assert "CHANGES (computed from the data):" in prompt
    assert "Since 2025-07-01" in prompt and '"signal": "HY OAS"' in prompt and "+60bp" in prompt
    assert '"Sahm Rule": "0.27"' in prompt
    assert "using ONLY the CHANGES section" in prompt


def test_ai_request_uses_current_model_options(fake_claude):
    ai_summary.generate_ai_summary({"macro_risk_score": 40}, [], "2026-10-15", force_refresh=True)
    req = fake_claude.requests[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["path"] == "beta.messages"                          # server-side refusal fallback is a beta
    assert req["betas"] == ["server-side-fallback-2026-07-01"] and req["fallbacks"] == "default"
    assert req["output_config"]["effort"] == "medium"
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert set(req["output_config"]["format"]["schema"]["required"]) == set(ai_summary.SUMMARY_FIELDS)
    assert "temperature" not in req                                # rejected (400) by Opus 5.5
    assert req["max_tokens"] >= 16000                              # thinking counts toward max_tokens


def test_ai_model_override_and_retired_model_fallback(fake_claude):
    fake_claude.secrets["CLAUDE_MODEL"] = "claude-retired-model"
    fake_claude.missing = ("claude-retired-model",)
    out = ai_summary.generate_ai_summary({"macro_risk_score": 40}, [], "2026-10-15", force_refresh=True)
    assert out["executive_summary"] == "- ok"
    tried = [r["model"] for r in fake_claude.requests]
    assert tried == ["claude-retired-model", "claude-opus-5-5"]    # override first, then the default
    first = fake_claude.requests[0]
    assert first["path"] == "messages" and "effort" not in first["output_config"]  # unknown model: no beta options


def test_ai_refusal_is_reported(fake_claude):
    fake_claude.stop_reason = "refusal"
    out = ai_summary.generate_ai_summary({"macro_risk_score": 40}, [], "2026-10-15", force_refresh=True)
    assert "declined" in out["_error"]


def test_ai_key_lookup_and_availability(monkeypatch):
    keys = {"ANTHROPIC_API_KEY": "anthropic-key"}
    monkeypatch.setattr(config, "get_secret", lambda name: keys.get(name, ""))
    assert ai_summary.claude_api_key() == "anthropic-key" and ai_summary.ai_summary_available()
    keys["CLAUDE_API_KEY"] = "claude-key"
    assert ai_summary.claude_api_key() == "claude-key"
    keys.clear()
    assert not ai_summary.ai_summary_available()
    assert ai_summary.generate_ai_summary({"x": 1}, [], "2026-10-15", force_refresh=True) is None


def test_changes_for_prompt_labels_size_and_direction():
    shocked = Signal("VIX", _daily(np.r_[np.full(300, 15.0) + np.sin(np.arange(300)), np.full(3, 30.0)]), "pts", True, "{:.1f}")
    item = ai_summary.changes_for_prompt(signal_changes([shocked], shocked.series.index[-5]))[0]
    assert item == {"signal": "VIX", "now": "30.0", "change": item["change"], "size_vs_typical": "large", "direction": "riskier"}


# ---------- newsletter notes

def test_refresh_what_changed_markdown():
    import refresh
    sig = Signal("10Y – 2Y", _daily(np.linspace(-0.2, 0.3, 300)), "%", False)
    md = refresh.what_changed_markdown(signal_changes([sig], sig.series.index[-6]), pd.Timestamp("2026-10-13"))
    assert md.startswith("# What changed since Tue Oct 13, 2026")
    assert "| 10Y – 2Y |" in md and "bp" in md and "safer" in md
    assert "No signals" in refresh.what_changed_markdown([], pd.Timestamp("2026-10-13"))


def test_moves_below_display_precision_are_unchanged():
    flat = _daily(np.r_[np.linspace(4.0, 4.2, 300), np.full(5, 4.2) + 0.001])   # +0.1bp
    c = signal_changes([Signal("10Y", flat, "%", True)], flat.index[-4])[0]
    assert c.delta_text == "unch" and c.worse is None
