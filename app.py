"""
Macro Dashboard — Private, local-first. Run: streamlit run app.py
"""
from __future__ import annotations

import inspect
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from dotenv import load_dotenv

load_dotenv()
import streamlit as st

import config  # reads FRED/Claude keys from env, .env, or Streamlit Secrets

log = logging.getLogger("macro_dashboard")

# Server-side log: appears in Streamlit Cloud "Manage app" → Logs (not in browser console)
print(f"[Macro Dashboard] FRED_API_KEY set: {bool(config.FRED_API_KEY)}, CLAUDE_API_KEY set: {bool(config.CLAUDE_API_KEY)}")

from charts.build import (
    build_valuation_chart,
    build_macro_risk_chart,
    build_yield_curve_chart,
    build_liquidity_chart,
    build_net_liquidity_chart,
    build_fci_chart,
    build_credit_spreads_chart,
    build_thermostat_chart,
    build_curves_chart,
    build_oil_chart,
    build_bitcoin_chart,
    build_bands_chart,
    build_rotation_ladder_chart,
    build_market_ratios_chart,
    build_btc_rainbow_chart,
    build_macro_radar_chart,
    build_deficit_pct_gdp_chart,
    build_debt_to_gdp_chart,
    build_interest_burden_chart,
    add_recession_shading,
    build_btc_cycle_loss_chart,
    build_btc_cycle_multiple_chart,
    build_equity_drawdown_chart,
)
from charts.macro_state import build_outcomes_chart, build_state_odds_chart
from charts.fed import build_fed_history_chart, build_fed_odds_chart
from charts.stress import build_scenario_chart, build_simulation_chart
from data import (
    fetch_closes,
    fetch_valuation_data,
    fetch_macro_risk_data,
    fetch_yield_curve_data,
    fetch_liquidity_data,
    fetch_rotation_ladder_data,
    fetch_market_ratios,
    fetch_oil_data,
    fetch_bitcoin_data,
    fetch_real_yield_data,
    fetch_fiscal_data,
    fetch_model_input_series,
    fetch_recession_periods,
    fetch_index_history,
)
from data import fed_inputs, point_in_time, store, stress_inputs
from models import (
    compute_risk_model,
    compute_net_liquidity,
    credit_stress,
    is_stale,
    screen,
    collect_signals,
    signal_changes,
    last_issue_date,
    warmup_start,
    risk_zone,
    prepare_regime_curves,
    change_over,
    latest_change,
    yoy_fetch_start,
)
from models.btc_metrics import compute_btc_snapshot
from models.btc_cycle_regression import compute_cycle_snapshot, cycle_history_table
from models import analogs, fed_model, gaps, macro_state, scenario_facts, scorecard, stress
from models.fed_odds import OUTCOMES
from models.fed_view import FUTURES, KALSHI, FedOdds, odds_history, odds_table
from models.equity_cycle_reference import detect_bear_markets, current_drawdown_snapshot

try:
    from pdf_report import build_dashboard_pdf, pdf_available
except ImportError:
    build_dashboard_pdf = None
    pdf_available = lambda: False
try:
    from news import fetch_recent_macro_news, rank_macro_relevance
except ImportError:
    fetch_recent_macro_news = lambda *a, **k: []
    rank_macro_relevance = lambda x, max_return=5: x[:max_return]
try:
    from ai_summary import (build_macro_signal_payload, changes_for_prompt, generate_ai_summary, generate_scenario_read,
                            ai_summary_available)
except ImportError:
    build_macro_signal_payload = lambda **k: {}
    changes_for_prompt = lambda changes, limit=8: []
    generate_ai_summary = lambda *a, **k: None
    generate_scenario_read = lambda facts, *a: (scenario_facts.fallback_text(facts), False)
    ai_summary_available = lambda: False

try:
    from plotly_export import export_plotly_to_png_or_error
except ImportError:
    def export_plotly_to_png_or_error(fig, *, width=800, height=450):
        return None, "plotly_export not available"


@st.cache_data(show_spinner=False, max_entries=64)
def _png_from_json(fig_json: str) -> tuple[bytes | None, str | None]:
    """Render a figure (passed as JSON so it hashes cheaply) to PNG. Cached so unchanged charts aren't re-exported."""
    return export_plotly_to_png_or_error(pio.from_json(fig_json), width=800, height=450)


def _png_export(fig, file_name: str, key: str) -> None:
    """'Export PNG' renders only when clicked, then offers the download (stays available on later reruns)."""
    flag = f"png_requested_{key}"
    if st.button("Export PNG", key=f"prep_{key}"):
        st.session_state[flag] = True
    if not st.session_state.get(flag):
        return
    with st.spinner("Rendering PNG…"):
        png, err = _png_from_json(fig.to_json())
    if png is not None:
        st.download_button("Download PNG", data=png, file_name=file_name, mime="image/png", key=f"dl_{key}")
    else:
        st.caption(f"PNG export unavailable: {err}")


def _fig_for_pdf(fig):
    """Return a copy of the figure with a light, print-friendly theme for the PDF report."""
    if fig is None:
        return None
    try:
        pdf_fig = go.Figure(fig)
        pdf_fig.update_layout(
            template="plotly_white",
            paper_bgcolor="white",
            plot_bgcolor="#fafafa",
            font=dict(color="#333333", size=11),
        )
        return pdf_fig
    except Exception:
        return fig


st.set_page_config(
    page_title="Macro Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Attractive UI: institutional dark theme, card sections, typography
st.markdown("""
<style>
    /* Container */
    .stApp { max-width: 1400px; margin: 0 auto; padding: 0 1rem 2rem; }
    /* Header */
    h1 {
        font-size: 1.75rem;
        font-weight: 700;
        color: #e6edf3;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    .subtitle {
        color: #8b949e;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    /* Chart sections as cards */
    div[data-testid="stVerticalBlock"] > div:has(> div[data-testid="stPlotlyChart"]) {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.25rem;
        margin: 1rem 0;
    }
    /* Section titles */
    h2 {
        font-size: 1.15rem;
        font-weight: 600;
        color: #e6edf3;
        margin-top: 1.75rem;
        margin-bottom: 0.25rem;
    }
    .section-desc {
        color: #8b949e;
        font-size: 0.875rem;
        margin-bottom: 1rem;
        line-height: 1.45;
    }
    /* Metrics row */
    [data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; color: #58a6ff; }
    /* Buttons */
    .stDownloadButton > button {
        border-radius: 8px;
        border: 1px solid #30363d;
        font-weight: 500;
    }
    /* Footer */
    .footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #30363d;
        color: #8b949e;
        font-size: 0.8rem;
    }
    .footer a { color: #58a6ff; text-decoration: none; }
    .footer a:hover { text-decoration: underline; }
    /* Readout panel chips */
    .readout-panel { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; margin-bottom: 1.25rem; padding: 0.75rem 1rem; background: #161b22; border: 1px solid #30363d; border-radius: 10px; }
    .readout-chip { display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.25rem 0.6rem; border-radius: 6px; font-size: 0.8rem; font-weight: 500; }
    .readout-chip--neutral { background: #21262d; color: #8b949e; border: 1px solid #30363d; }
    /* Text colors chosen for >= 4.5:1 contrast on the tinted chip backgrounds (WCAG AA) */
    .readout-chip--green { background: rgba(63, 185, 80, 0.2); color: #56d364; border: 1px solid rgba(63, 185, 80, 0.4); }
    .readout-chip--red { background: rgba(248, 81, 73, 0.2); color: #ff7b72; border: 1px solid rgba(248, 81, 73, 0.4); }
    .readout-chip--yellow { background: rgba(210, 153, 34, 0.2); color: #e3b341; border: 1px solid rgba(210, 153, 34, 0.4); }
    .readout-label { color: #8b949e; font-size: 0.75rem; margin-right: 0.15rem; }
    /* Today's Snapshot per tab */
    .snapshot-panel { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1.25rem; }
    .snapshot-title { font-size: 0.8rem; font-weight: 600; color: #8b949e; margin-bottom: 0.5rem; text-transform: uppercase; letter-spacing: 0.03em; }
    /* Heading scale: h1 page title > h2 sections > h3 charts (st.title/header/subheader set their own sizes) */
    [data-testid="stHeading"] h1, h1 { font-size: 1.75rem !important; }
    [data-testid="stHeading"] h2 { font-size: 1.3rem !important; font-weight: 650 !important; padding-top: 0.75rem !important; }
    [data-testid="stHeading"] h3, h3 { font-size: 1.05rem !important; font-weight: 600 !important; color: #e6edf3; }
    /* Visually hidden text for screen readers (e.g. "riskier" on color-coded chips) */
    .sr-only { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden;
               clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0; }
    .chip-key { color: #8b949e; font-size: 0.8rem; margin: -0.75rem 0 1rem; }
    /* Larger tap targets for radio options (WCAG 2.5.8: >= 24px) */
    div[data-testid="stRadio"] label { min-height: 32px; align-items: center; }
    @media (max-width: 640px) {
        /* Model-input cards two per row instead of one */
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) { flex-wrap: wrap !important; flex-direction: row !important; gap: 0.25rem 1rem !important; }
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"] {
            flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important; width: calc(50% - 1rem) !important; }
        div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) > div[data-testid="stColumn"]:not(:has(div[data-testid="stMetric"])) { display: none !important; }
        /* What changed: top 4 moves on phones (the full table is in the expander) */
        .changes-panel .readout-chip:nth-child(n+5) { display: none; }
        .readout-chip { font-size: 0.85rem; }
    }
</style>
""", unsafe_allow_html=True)

st.title("Macro Dashboard", anchor=False)
st.markdown('<p class="subtitle">Macro (Core) · Markets (Oil, BTC) · Regimes & Bands · Fiscal</p>', unsafe_allow_html=True)


def _roc_1y(series: pd.Series | None) -> float | None:
    """1-year rate of change in percent, by calendar date (works for any frequency / ffilled data)."""
    return latest_change(series)


def _md(text: str) -> str:
    """Escape '$' so Streamlit markdown doesn't render dollar amounts as LaTeX math."""
    return (text or "").replace("$", "\\$")


def _metric_note(label: str, value: str, note: str = "") -> None:
    """A metric with a plain caption. (Passing a label as `delta` adds a colored ↑ arrow it hasn't earned.)"""
    st.metric(label, _md(value))  # values like "$32,785–$34,583" would otherwise render as LaTeX
    if note:
        st.caption(_md(note))


def _as_of(series: pd.Series | None) -> str:
    """Date of the latest observation, at the series' own granularity ('Sep 2026', 'Q3 2026', 'Oct 9')."""
    if series is None:
        return ""
    s = series.dropna()
    if s.empty:
        return ""
    d = s.index[-1]
    gap = s.index.to_series().diff().dt.days.tail(6).median() if len(s) > 1 else 1
    if gap >= 300:
        return f"{d.year}"
    if gap >= 80:
        return f"Q{d.quarter} {d.year}"
    if gap >= 25:
        return f"{d:%b %Y}"
    return f"{d:%b} {d.day}"


_METRIC_HAS_ARROW_OPTION = "delta_arrow" in inspect.signature(st.metric).parameters  # Streamlit >= 1.4x


def _change_text(series: pd.Series, kind: str | None) -> str | None:
    """1-year change as display text starting with its sign (Streamlit picks the arrow/color from the sign).
    kind: "pct" (% change, for levels), "bp" (rates/spreads in %), "pp" (percentage points), "pts", None."""
    if kind is None:
        return None
    if kind == "pct":
        v = latest_change(series)
        return None if v is None else f"{v:+.1f}% 1Y"
    v = latest_change(series, pct=False)
    if v is None:
        return None
    if kind == "bp":
        return f"{v * 100:+.0f}bp 1Y"
    if kind == "pp":
        return f"{v:+.1f}pp 1Y"
    return f"{v:+.2f} 1Y"


def _model_input_cards(items: list[tuple]) -> None:
    """Render a row of model input cards.
    Each item: (label, value_str, change, higher_is_worse[, series]) where change is display text from
    _change_text() (or a float % change); with a series, shows its as-of date."""
    if not items:
        return
    cols = st.columns(6)  # fixed grid so cards line up across groups and tabs
    for i, (label, value_str, change, higher_is_worse, *rest) in enumerate(items):
        with cols[i % len(cols)]:
            if isinstance(change, (int, float)):
                change = f"{change:+.1f}% 1Y"
            # Changes that round to zero ("+0bp", "-0.0%") read "unch", gray and (where supported) arrowless
            flat = change is not None and not re.search(r"[1-9]", change.split(" ")[0])
            if flat:
                change = "unch 1Y"
            delta_color = "off" if change is None or flat else ("inverse" if higher_is_worse else "normal")
            extra = {"delta_arrow": "off"} if flat and _METRIC_HAS_ARROW_OPTION else {}
            st.metric(label, value_str, delta=change, delta_color=delta_color, **extra)
            as_of = _as_of(rest[0]) if rest else ""
            if as_of:
                st.caption(f"as of {as_of}")

if not config.FRED_API_KEY:
    # Brief diagnostic (no secret values): helps debug Streamlit Cloud Secrets
    has_secrets = fred_in_secrets = False
    try:
        if hasattr(st, "secrets"):
            keys = getattr(st.secrets, "keys", None)
            secret_keys = list(keys()) if keys else []
            has_secrets = len(secret_keys) > 0
            fred_in_secrets = "FRED_API_KEY" in secret_keys
    except Exception:
        pass
    st.warning(
        "Set **FRED_API_KEY** in your environment (or `.env`) to load macro data. "
        "[Get a free key](https://fred.stlouisfed.org/docs/api/api_key.html)."
    )
    with st.expander("Diagnostic (no keys shown)"):
        st.write(f"- Secrets available: **{has_secrets}**")
        st.write(f"- `FRED_API_KEY` in Secrets: **{fred_in_secrets}**")
        st.write("**Where to see server logs:** On your app page, click **Manage app** (bottom-right). In the panel that opens, check the **Logs** tab. You should see a line like `[Macro Dashboard] FRED_API_KEY set: True/False` when the app runs—that’s the server-side truth. (Browser Console / F12 is client-side and will not show this.)")
        st.write("If the log says `False` or you don’t see that line, push this repo, add the key in Settings → Secrets as `FRED_API_KEY = \"...\"`, then **Reboot** the app.")

# Sidebar: refresh, lookback, overlays and toggles
with st.sidebar:
    st.subheader("Data", anchor=False)
    lookback = st.selectbox("Macro lookback", config.LOOKBACK_OPTIONS, index=2)  # 5y default
    show_market_overlay = st.checkbox("Show Market Overlay (S&P 500)", value=False)
    show_10y_3m_lines = st.checkbox("Show 10Y and 3M lines (Yield Curve)", value=False)
    show_event_markers = st.checkbox("Show event markers", value=False)
    st.subheader("Markets", anchor=False)
    oil_log_scale = st.checkbox("Oil: log scale", value=False)
    oil_show_yoy = st.checkbox("Oil: show YoY %", value=False)
    oil_show_cpi = st.checkbox("Oil: show CPI YoY overlay", value=False)
    btc_log_scale = st.checkbox("Bitcoin: log scale", value=True)
    btc_show_liquidity = st.checkbox("Bitcoin: overlay Liquidity YoY", value=False)
    btc_show_real_yield = st.checkbox("Bitcoin: overlay Real yields (10Y TIPS)", value=False)
    btc_rainbow_k = st.slider("BTC Rainbow band width (k σ)", min_value=0.25, max_value=3.0, value=2.0, step=0.25, help="Terminal price proxy = midline − k×stdev. Regression uses full history.")
    st.caption("BTC regression uses full history for stability; chart display follows lookback.")
    st.subheader("Regimes & Bands", anchor=False)
    spx_log_scale = st.checkbox("SPX Regime Bands: log scale", value=False)
    use_fred_only_last_chart = st.checkbox(
        "Use FRED-only for final chart (no Yahoo)",
        value=False,
        help="Show Macro Regime (FRED) instead of Rotation Ladder when Yahoo is blocked.",
    )
    st.subheader("AI & News", anchor=False)
    enable_ai = st.checkbox(
        "Enable AI Interpretation",
        value=bool(config.CLAUDE_API_KEY),
        help="Show AI-generated executive summary (Anthropic Claude). Requires CLAUDE_API_KEY or ANTHROPIC_API_KEY in Secrets or .env.",
    )
    include_macro_drivers = st.checkbox("Include Macro Drivers headlines", value=True, help="Show 3–5 recent macro-relevant headlines.")
    if st.button("Refresh data"):
        st.cache_data.clear()
        st.rerun()

def _year_before(start: str | None) -> str | None:
    """Fetch start for YoY series: a year (plus margin) before `start`, so the YoY line covers the whole window."""
    return yoy_fetch_start(start)


def _from(obj, start: str | None):
    """Rows on/after `start` (None = everything)."""
    if start is None or obj is None or len(obj) == 0:
        return obj
    return obj[obj.index >= pd.Timestamp(start)]


@st.cache_data(ttl=3600, show_spinner="Loading FRED and market data…")
def load_all(lookback: str) -> dict:
    """Fetch everything in parallel. Yahoo-backed data (rotation ladder, BTC) loads even without a FRED key."""
    obs_start = config.lookback_to_observation_start(lookback)
    tasks = {
        "ladder": lambda: fetch_rotation_ladder_data(start=obs_start),
        "market_ratios": lambda: fetch_market_ratios(start=yoy_fetch_start(obs_start)),  # 1Y change needs a year
        # Full history: the WMAs (up to 300 weeks) and the rainbow regression need it; charts trim to the
        # lookback. FRED first, Yahoo fallback (also used when there is no FRED key).
        "btc": lambda: fetch_bitcoin_data(observation_start=None),
    }
    if config.FRED_API_KEY:
        tasks.update({
            "val_full": lambda: fetch_valuation_data(observation_start=_year_before(obs_start)),  # CPI YoY needs a year
            # Extra history so the composite / thermostat are warmed up on the first displayed day
            "risk_full": lambda: fetch_macro_risk_data(observation_start=warmup_start(obs_start)),
            "yield": lambda: fetch_yield_curve_data(observation_start=obs_start),
            "liquidity_full": lambda: fetch_liquidity_data(observation_start=_year_before(obs_start)),
            "oil": lambda: fetch_oil_data(observation_start=obs_start),
            "real_yield": lambda: fetch_real_yield_data(observation_start=obs_start),
            "fiscal": lambda: fetch_fiscal_data(observation_start=obs_start),
            "model_inputs": lambda: fetch_model_input_series(observation_start=_year_before(obs_start)),
            "recessions": lambda: fetch_recession_periods(observation_start=obs_start),
        })
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {name: pool.submit(fn) for name, fn in tasks.items()}
    out = {}
    for name, fut in futures.items():
        try:
            out[name] = fut.result()
        except Exception as e:  # one failed source shouldn't blank the dashboard
            log.warning("load_all: %s failed: %s", name, e)
            out[name] = None
    return out


@st.cache_data(ttl=3600)
def compute_risk(risk_full: pd.DataFrame, display_start: str | None) -> tuple[pd.Series, pd.Series]:
    """(composite, Market Risk Level 0–100), warmed up on the extra history and trimmed to the lookback.
    Cached: shared by the readout, charts, bands and AI payload."""
    if risk_full.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    return compute_risk_model(risk_full, display_start)


_data, _unit_problems = screen(load_all(lookback))
_empty_df, _empty_s = pd.DataFrame(), pd.Series(dtype=float)
val_full = _data.get("val_full") if _data.get("val_full") is not None else _empty_df
risk_full = _data.get("risk_full") if _data.get("risk_full") is not None else _empty_df
yield_df = _data.get("yield") if _data.get("yield") is not None else _empty_df
liquidity_full = _data.get("liquidity_full") if _data.get("liquidity_full") is not None else _empty_df
oil_df = _data.get("oil") if _data.get("oil") is not None else _empty_df
fiscal_df = _data.get("fiscal") if _data.get("fiscal") is not None else _empty_df
ladder_df = _data.get("ladder") if _data.get("ladder") is not None else _empty_df
market_ratios_full = _data.get("market_ratios") if _data.get("market_ratios") is not None else _empty_df
btc_series = _data.get("btc") if _data.get("btc") is not None else _empty_s
real_yield_series = _data.get("real_yield") if _data.get("real_yield") is not None else _empty_s
model_input_series = _data.get("model_inputs") or {}
recession_periods = _data.get("recessions") or []

obs_start = config.lookback_to_observation_start(lookback)
# Display windows: risk data was fetched with a warm-up, liquidity a year early (for YoY)
risk_df = _from(risk_full, obs_start)
val_df = _from(val_full, obs_start)
liquidity_df = _from(liquidity_full, obs_start)

_failed = [name for name, value in _data.items() if value is None]
if _failed:
    st.warning(f"Some data sources failed to load ({', '.join(_failed)}); charts that need them are hidden. See server logs.")
if _unit_problems:
    st.warning(_md("Left out of the charts, scores and AI summary, because the numbers are outside their expected range "
                   "(a possible unit or data error): " + "; ".join(_unit_problems) + "."))


@st.cache_data(ttl=600, show_spinner=False)
def load_fed_view(folder: str) -> FedOdds | None:
    """Fed odds from the private archive, or None if it doesn't exist yet. Reads only; the collector does the fetching."""
    conn = store.connect_read_only(Path(folder))
    if conn is None:
        return None
    try:
        return fed_inputs.load_view(conn, pd.Timestamp.now(tz="UTC"))
    finally:
        conn.close()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_fed_model(folder: str, day: pd.Timestamp) -> dict | None:
    """The Fed model's odds for the next decision, made on `day`, and its backtest. None until the collector has saved its inputs."""
    conn = store.connect_read_only(Path(folder))
    if conn is None:
        return None
    try:
        source, decisions = fed_inputs.load_model_source(conn), fed_inputs.load_decisions(conn)
    finally:
        conn.close()
    if source is None:
        return None
    upcoming = fed_inputs.scheduled_decisions()
    upcoming = upcoming[upcoming >= day]
    made = fed_model.forecast(source, decisions, upcoming[0], day) if len(upcoming) else {}
    scores = fed_model.backtest(fed_model.build_sample(source, decisions, config.GATE_HORIZON))
    return {"decision": upcoming[0] if len(upcoming) else None, "made": made, "scores": scores,
            "beats_rules": fed_model.beats_baselines(scores)}


@st.cache_data(ttl=600, show_spinner=False)
def load_forecast_log(folder: str) -> dict | None:
    """Saved forecasts and their scores, the latest run of each job, and series with no recent reading."""
    conn = store.connect_read_only(Path(folder))
    if conn is None:
        return None
    try:
        forecasts = store.read_forecasts(conn)
        today = pd.Timestamp.today().normalize()
        dates = {sid: store.recent_dates(conn, sid) for sid in (*config.fred_series_ids(), config.STOCKS)}
        return {"forecasts": forecasts, "scored": scorecard.score_forecasts(forecasts, store.read_outcomes(conn)), "runs": store.last_runs(conn),
                "stale": {sid: d[-1] if len(d) else None for sid, d in dates.items() if is_stale(d, today)}}
    finally:
        conn.close()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_macro_state(folder: str) -> dict | None:
    """Macro state by month, today's analogs and the backtest, from the private archive. None if there's no archive or no
    vintages in it yet."""
    conn = store.connect_read_only(Path(folder))
    if conn is None:
        return None
    try:
        source = point_in_time.load(conn, list(macro_state.INPUTS))
    finally:
        conn.close()
    if not source.first_vintage:
        return None
    history = macro_state.state_history(source, pd.Timestamp.today().normalize())
    if history.empty:
        return None
    return {"history": history, "analogs": analogs.find_analogs(history),
            "scores": analogs.score_table(analogs.backtest(history))}


@st.cache_data(ttl=3600, show_spinner=False)
def load_private_prices(tickers: tuple[str, ...]) -> dict[str, pd.Series]:
    """Full price history for the stress tests. Names stay out of the logs."""
    return fetch_closes(list(tickers), private=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_stress_factors(folder: str, _stocks: pd.Series, stocks_through: str) -> tuple[pd.DataFrame, float] | None:
    """(daily factor levels, short-term interest rate as a fraction) from the private archive. None if there's no archive."""
    conn = store.connect_read_only(Path(folder))
    if conn is None:
        return None
    try:
        bills = store.read_series(conn, "DGS3MO").dropna()
        return stress_inputs.load_factor_levels(conn, _stocks), float(bills.iloc[-1]) / 100
    finally:
        conn.close()


@st.cache_data(ttl=86400)
def load_equity_cycle_history():
    """Long-history (period='max') daily close for S&P 500 / NASDAQ, for bear-market
    detection. Cached separately (daily TTL) since it doesn't depend on lookback."""
    out = {}
    for label, ticker in config.EQUITY_CYCLE_TICKERS.items():
        try:
            out[label] = fetch_index_history(ticker, period="max")
        except Exception:
            out[label] = pd.Series(dtype=float)
    return out


# Optional S&P 500 overlay (SPX/SP500 from valuation data), aligned to each chart's lookback
overlay_val = None
overlay_risk = None
if show_market_overlay and not val_df.empty and "SP500" in val_df.columns:
    s = val_df["SP500"].dropna()
    if not s.empty and s.iloc[0] != 0:
        overlay_val = (s / s.iloc[0]) * 100
    if not risk_df.empty and overlay_val is not None:
        aligned = val_df["SP500"].reindex(risk_df.index).ffill().dropna()
        if not aligned.empty and aligned.iloc[0] != 0:
            overlay_risk = (aligned / aligned.iloc[0]) * 100

# Composite + Thermo (0-100) for the risk charts, Regimes bands and readout
composite_series, thermo_series = compute_risk(risk_full, obs_start)
net_liquidity_series = _from(compute_net_liquidity(liquidity_full), obs_start)


def _latest_text(fig) -> str:
    """'Latest: <series> <value> on <date>' — a text alternative for time-series charts. Uses the price trace if
    there is one (e.g. BTC price rather than the rainbow midline), else the first legend trace. Charts whose x axis
    isn't dates (e.g. cycle numbers) get no caption."""
    traces = [tr for tr in fig.data
              if getattr(tr, "showlegend", None) is not False and getattr(tr, "y", None) is not None and len(tr.y)
              and not getattr(tr, "fill", None)]  # skip shaded areas (e.g. the yield curve's inversion fill)
    traces.sort(key=lambda tr: "price" not in (tr.name or "").lower())  # stable: price traces first
    for tr in traces:
        if tr.x is None or not len(tr.x) or isinstance(tr.x[0], (int, float, np.integer, np.floating)):
            return ""
        ys = pd.to_numeric(pd.Series(tr.y), errors="coerce")
        if ys.notna().any():
            i = ys.last_valid_index()
            v, x = float(ys[i]), pd.Timestamp(tr.x[i])
            value = f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"
            return f"Latest: {tr.name} {value} on {x:%b} {x.day}, {x.year}"
    return ""


def _plot(fig, key: str, shade_recessions: bool = True, describe: bool = True) -> None:
    """Render a chart, with NBER recession shading on time-series charts (also kept in PNG exports).
    On screen the chart's own title is dropped (the section heading above says the same; PNG exports keep it),
    Plotly's toolbar is hidden (on phones it covered the legend; drag-zoom, double-tap reset and Streamlit's
    fullscreen still work, and PNG export has its own button), and a caption gives the latest value."""
    if shade_recessions:
        add_recession_shading(fig, recession_periods)
    title, top = fig.layout.title.text, fig.layout.margin.t
    fig.update_layout(title_text=None, margin_t=44)
    try:
        st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})
    finally:
        fig.update_layout(title_text=title, margin_t=top)
    if describe:
        latest = _latest_text(fig)
        if latest:
            st.caption(latest)

# Liquidity YoY (WALCL) for readout, model inputs and BTC overlay
liquidity_yoy_series = None
if not liquidity_full.empty and "WALCL" in liquidity_full.columns:
    liquidity_yoy_series = _from(change_over(liquidity_full["WALCL"]), obs_start)
    if liquidity_yoy_series.empty:
        liquidity_yoy_series = None
# BTC is fetched with full history (for WMAs / regression); charts show the lookback window
btc_display = btc_series[btc_series.index >= pd.Timestamp(obs_start)] if obs_start and not btc_series.empty else btc_series
# CPI for oil overlay (from macro risk INFLATION = CPIAUCSL)
cpi_series = risk_full["INFLATION"].dropna() if not risk_full.empty and "INFLATION" in risk_full.columns else None  # history for YoY
# BTC snapshot (WMAs, ROC, distances, Balanced/Terminal); terminal_k from sidebar
btc_snapshot = compute_btc_snapshot(btc_series, terminal_k=btc_rainbow_k) if btc_series is not None and not btc_series.empty else {}
# BTC cycle regression: live price vs. projected bottom band, days elapsed, bull-gain divergence
btc_cycle_snapshot = compute_cycle_snapshot(btc_snapshot.get("price")) if btc_snapshot and btc_snapshot.get("price") is not None else {}
btc_cycle_history = cycle_history_table()
# Equity bear-market reference (S&P 500 / NASDAQ): long history, algorithmic drawdown detection
try:
    equity_cycle_series = load_equity_cycle_history()
except Exception:
    equity_cycle_series = {}
equity_bear_events = {label: detect_bear_markets(s, threshold=config.BEAR_MARKET_THRESHOLD) for label, s in equity_cycle_series.items()}
equity_drawdown_snapshot = {label: current_drawdown_snapshot(s) for label, s in equity_cycle_series.items()}
# Oil snapshot (current WTI, 4W ROC, 52W ROC)
oil_snapshot = {}
if not oil_df.empty and "DCOILWTICO" in oil_df.columns:
    oil_price = oil_df["DCOILWTICO"].dropna()
    if len(oil_price) >= 2:
        oil_snapshot["price"] = float(oil_price.iloc[-1])
        oil_snapshot["roc4w"] = latest_change(oil_price, pd.Timedelta(weeks=4))
        oil_snapshot["roc52w"] = latest_change(oil_price)


# ----- Current Readout Panel -----
def _readout_chip(label: str, value: str, style: str = "neutral", title: str = "", sr_text: str = "") -> str:
    value = value.replace("$", "&#36;")  # keep "$" out of Streamlit's LaTeX parsing
    tip = f' title="{title}"' if title else ""
    return f'<span class="readout-chip readout-chip--{style}"{tip}><span class="readout-label">{label}</span>{value}{sr_text}</span>'


macro_score = ""
zone_label = ""
liquidity_status = ""
yield_status = ""
yield_mom_status = ""
fci_status = ""
credit_status = ""

if not thermo_series.empty:
    latest_thermo = thermo_series.iloc[-1]
    macro_score = f"{latest_thermo:.0f}/100"
    zone_label = risk_zone(latest_thermo)

if liquidity_yoy_series is not None:
    liquidity_status = "Expanding" if liquidity_yoy_series.iloc[-1] >= 0 else "Contracting"

last_spread_val = None
last_roc_90_val = None
if not yield_df.empty and "DGS10" in yield_df.columns and "DGS3MO" in yield_df.columns:
    spread = yield_df["DGS10"].sub(yield_df["DGS3MO"]).dropna()
    if not spread.empty:
        last_spread_val = spread.iloc[-1]
        yield_status = "Inverted" if last_spread_val < 0 else "Normal"
        last_roc_90_val = latest_change(spread, pd.Timedelta(days=90), pct=False)
        if last_roc_90_val is not None:
            yield_mom_status = "Steepening" if last_roc_90_val > 0 else "Flattening"

last_10y2y_val = None
if not yield_df.empty and "T10Y2Y" in yield_df.columns:
    _t = yield_df["T10Y2Y"].dropna()
    if not _t.empty:
        last_10y2y_val = float(_t.iloc[-1])

if not risk_df.empty and "CREDIT_TIGHTENING" in risk_df.columns:
    nfci = risk_df["CREDIT_TIGHTENING"].dropna()
    if not nfci.empty:
        fci_status = "Tight" if nfci.iloc[-1] > 0 else "Easy"

if not risk_df.empty and "CREDIT_STRESS" in risk_df.columns:
    hy = risk_df["CREDIT_STRESS"].dropna()
    if not hy.empty:
        credit_status = credit_stress(hy.iloc[-1])

# Build readout chips (only show when we have data)
chips = []
if macro_score and zone_label:
    chips.append(_readout_chip("Macro Risk", f"{macro_score} ({zone_label})", "neutral"))
if liquidity_status:
    chips.append(_readout_chip("Liquidity", liquidity_status, "green" if liquidity_status == "Expanding" else "red"))
if yield_status and last_spread_val is not None:
    chips.append(_readout_chip("Yield Curve", f"{last_spread_val:.2f}% ({yield_status})", "red" if yield_status == "Inverted" else "green"))
if last_10y2y_val is not None:
    chips.append(_readout_chip("10Y–2Y", f"{last_10y2y_val:.2f}%", "red" if last_10y2y_val < 0 else "green"))
if yield_mom_status and last_roc_90_val is not None:
    chips.append(_readout_chip("YC Momentum", f"{last_roc_90_val:.2f} ({yield_mom_status})", "green" if yield_mom_status == "Steepening" else "yellow"))
if fci_status:
    chips.append(_readout_chip("Financial Conditions", fci_status, "red" if fci_status == "Tight" else "green"))
if credit_status:
    chip_style = "red" if credit_status == "High" else "yellow" if credit_status == "Moderate" else "green"
    chips.append(_readout_chip("Credit Stress", credit_status, chip_style))
_sahm = model_input_series.get("SAHMREALTIME")
if _sahm is not None and not _sahm.dropna().empty:
    _sv = float(_sahm.dropna().iloc[-1])  # >= 0.5 pp has marked the start of every recession since 1970
    chips.append(_readout_chip("Sahm Rule", f"{_sv:.2f} (trigger 0.50)", "red" if _sv >= 0.5 else "yellow" if _sv >= 0.3 else "green"))

if chips:
    st.markdown('<div class="readout-panel">' + "".join(chips) + "</div>", unsafe_allow_html=True)

# ----- What changed (computed from the data: value now vs. value at the reference date) -----
_signals = collect_signals(
    val_df=val_df, risk_full=risk_full, yield_df=yield_df, liquidity_full=liquidity_full,
    model_inputs=model_input_series, thermo=thermo_series, btc=btc_series, oil_df=oil_df,
    market_ratios=market_ratios_full,
)
_today = pd.Timestamp(date.today())
_last_issue = last_issue_date(_today)
_since_options = {
    f"Since last issue ({_last_issue:%a %b} {_last_issue.day})": _last_issue,
    "1 week": _today - pd.Timedelta(weeks=1),
    "1 month": _today - pd.DateOffset(months=1),
}
changes_since = None
signal_moves = []
if _signals:
    st.header("What changed", anchor=False)
    _since_label = st.radio("Compare with", list(_since_options), horizontal=True,
                            label_visibility="collapsed", key="changes_since")
    changes_since = _since_options[_since_label]
    signal_moves = signal_changes(_signals, changes_since)
    if signal_moves:
        _chips = []
        for c in signal_moves[:8]:
            style = "neutral" if c.worse is None else ("red" if c.worse else "green")
            arrow = "▲" if c.delta > 0 else "▼" if c.delta < 0 else "■"
            unusual = c.zscore is not None and abs(c.zscore) >= 2
            tip = f"{abs(c.zscore):.1f}× a typical move over this period" if c.zscore is not None else ""
            sr = "" if c.worse is None else f'<span class="sr-only"> ({"riskier" if c.worse else "safer"})</span>'
            _chips.append(_readout_chip(c.label, f"{c.now_text} {arrow} {c.delta_text}" + (" · unusual" if unusual else ""), style, tip, sr))
        st.markdown('<div class="readout-panel changes-panel">' + "".join(_chips) + "</div>", unsafe_allow_html=True)
        st.markdown('<p class="chip-key">Red = adds risk · Green = reduces risk · Gray = neither. Arrows show which way the number moved.</p>',
                    unsafe_allow_html=True)
        with st.expander(f"All {len(signal_moves)} changes since {changes_since:%b} {changes_since.day} (largest relative to normal first)"):
            st.dataframe(pd.DataFrame([{
                "Signal": c.label,
                "Now": c.now_text,
                "Change": c.delta_text,
                "vs. typical": f"{abs(c.zscore):.1f}×" if c.zscore is not None else "—",
                "Direction": "—" if c.worse is None else ("riskier" if c.worse else "safer"),
                "Latest data": f"{c.as_of:%b} {c.as_of.day}, {c.as_of.year}",
            } for c in signal_moves]), hide_index=True)
    else:
        st.caption(f"No new data since {changes_since:%b} {changes_since.day}.")

# ----- AI Interpretation + Macro Drivers -----
@st.cache_data(ttl=900, show_spinner=False)
def _cached_news() -> list[dict]:
    """Macro headlines, refreshed at most every 15 minutes (fetching them on every click cost ~1s)."""
    return fetch_recent_macro_news(max_articles=12, max_age_days=7)


ai_result = None
macro_drivers_list = []
if include_macro_drivers:
    with st.spinner("Fetching macro headlines…"):
        _news = _cached_news()
        macro_drivers_list = rank_macro_relevance(_news, max_return=5)

def _btc_zone(snapshot: dict) -> str | None:
    """Where BTC sits vs. its log-regression midline (Balanced) and lower band (Terminal)."""
    price, mid, low = snapshot.get("price"), snapshot.get("balanced_price"), snapshot.get("terminal_price")
    if price is None or mid is None:
        return None
    if low is not None and price < low:
        return "below terminal band"
    return "below midline" if price < mid else "above midline"


def _last(df: pd.DataFrame, col: str) -> float | None:
    """Latest non-missing value of a column (FRED frames are not forward-filled), or None."""
    if df.empty or col not in df.columns:
        return None
    s = df[col].dropna()
    return float(s.iloc[-1]) if not s.empty else None


if enable_ai:
    payload = build_macro_signal_payload(
        macro_risk_score=float(thermo_series.iloc[-1]) if not thermo_series.empty else None,
        macro_risk_zone=zone_label or None,
        liquidity_yoy=float(liquidity_yoy_series.iloc[-1]) if liquidity_yoy_series is not None and not liquidity_yoy_series.empty else None,
        liquidity_trend="improving" if liquidity_status == "Expanding" else ("contracting" if liquidity_status == "Contracting" else None),
        yield_curve_spread=last_spread_val,
        yield_curve_state=yield_status or None,
        yield_curve_momentum=last_roc_90_val,
        credit_spread=_last(risk_df, "CREDIT_STRESS"),
        credit_stress_state=credit_status or None,
        financial_conditions=fci_status or None,
        spx_regime_zone=zone_label or None,
        btc_price=float(btc_snapshot.get("price")) if btc_snapshot and btc_snapshot.get("price") is not None else None,
        btc_zone=_btc_zone(btc_snapshot) if btc_snapshot else None,
        oil_price=oil_snapshot.get("price"),
        oil_roc_1y=oil_snapshot.get("roc52w"),
        deficit_pct_gdp=_last(fiscal_df, "DEFICIT_PCT_GDP"),
        debt_to_gdp=_last(fiscal_df, "DEBT_PCT_GDP"),
        interest_burden_pct=_last(fiscal_df, "INTEREST_PCT_GDP"),
        readings={sig.label: sig.fmt.format(sig.series.iloc[-1]) for sig in _signals},
        changes=changes_for_prompt(signal_moves),
        changes_since=f"{changes_since:%Y-%m-%d}" if changes_since is not None else None,
    )
    with st.spinner("Generating AI interpretation…"):
        ai_result = generate_ai_summary(payload, macro_drivers_list, date.today().isoformat())

if enable_ai or include_macro_drivers:
    if ai_result and ai_result.get("_error"):
        st.header("AI Interpretation", anchor=False)
        st.error(f"AI request failed: {ai_result['_error']}")
        st.caption("Charts and raw signals are still current.")
    elif ai_result and "executive_summary" in ai_result:
        st.header("AI Interpretation", anchor=False)
        with st.container():
            st.markdown("**Executive summary**")
            st.markdown(_md(ai_result.get("executive_summary", "")))
            if ai_result.get("what_changed"):
                st.markdown("**What changed**")
                st.markdown(_md(ai_result.get("what_changed", "")))
            if ai_result.get("what_to_watch"):
                st.markdown("**What to watch**")
                st.markdown(_md(ai_result.get("what_to_watch", "")))
            if ai_result.get("drivers_paragraph"):
                st.markdown(_md(ai_result.get("drivers_paragraph", "")))
            if ai_result.get("chart_insights"):
                st.markdown("**What the charts say about today’s economy**")
                st.markdown(_md(ai_result.get("chart_insights", "")))
            if ai_result.get("asset_implications"):
                st.markdown("**Asset implications**")
                st.markdown(_md(ai_result.get("asset_implications", "")))
        st.divider()
    elif enable_ai and not ai_result:
        st.caption(
            "AI interpretation unavailable. Add **CLAUDE_API_KEY** in Settings → Secrets (Streamlit Cloud) or `CLAUDE_API_KEY` in `.env` / `.streamlit/secrets.toml` (local), save, then **Reboot** the app. Charts and raw signals are still current."
        )
    if macro_drivers_list:
        st.header("Macro Drivers", anchor=False)
        for a in macro_drivers_list:
            with st.expander(_md(f"{a.get('title', '')} — {a.get('source', '')} ({a.get('date', '')})")):
                st.markdown(_md(a.get("summary", "")))
                if a.get("link"):
                    st.markdown(f"[Read more]({a['link']})")
        st.divider()

# Tab 3 "last" chart: rotation ladder, or FRED-only regime curves when Yahoo is off/unavailable
fig4 = None
last_chart_header = "Rotation Ladder"
last_chart_desc = "Z-score normalized relative strength ratios (risk-on → defensive). Higher line = that ratio outperforming."
if use_fred_only_last_chart or ladder_df.empty:
    regime_curves = prepare_regime_curves(val_df, risk_df)
    fig4 = build_curves_chart(regime_curves, title="Macro Regime (FRED) — 100 = start")
    last_chart_header = "Macro Regime (FRED)"
    last_chart_desc = "FRED-only: S&P 500, Liquidity (WALCL), NFCI, HY spread — rebased to 100 at start."
else:
    fig4 = build_rotation_ladder_chart(ladder_df)


def _build_pdf_summary(ai_summary=None, macro_drivers=None) -> dict:
    """Page-1 section for the PDF: snapshot, Macro Radar, AI interpretation and macro drivers."""
    snapshot = {}
    if macro_score and zone_label:
        snapshot["macro_score"] = macro_score
        snapshot["zone_label"] = zone_label
    if liquidity_status:
        snapshot["liquidity_status"] = liquidity_status
    if yield_status and last_spread_val is not None:
        snapshot["yield_status"] = yield_status
        snapshot["spread_val"] = f"{last_spread_val:.2f}%"
    if credit_status:
        snapshot["credit_status"] = credit_status
    if fci_status:
        snapshot["fci_status"] = fci_status
    extra = []
    if not net_liquidity_series.empty:
        extra.append(("Net Liquidity", f"${net_liquidity_series.iloc[-1] / 1e6:.2f}T"))
    if last_10y2y_val is not None:
        extra.append(("Yield Curve (10Y–2Y)", f"{last_10y2y_val:.2f}%"))
    if _sahm is not None and not _sahm.dropna().empty:
        extra.append(("Sahm Rule", f"{float(_sahm.dropna().iloc[-1]):.2f} (recession signal at 0.50)"))
    snapshot["extra"] = extra
    return {
        "type": "summary",
        "title": "Executive Summary",
        "report_date": date.today().isoformat(),
        "lookback_label": lookback,
        "data_sources": "FRED, Yahoo Finance",
        "snapshot": snapshot,
        "radar_fig": build_macro_radar_chart(risk_df, liquidity_full, yield_df, thermo_series),
        "ai_summary": ai_summary,
        "macro_drivers": macro_drivers or [],
        "changes_since": f"{changes_since:%a %b} {changes_since.day}" if changes_since is not None else None,
        "changes": changes_for_prompt(signal_moves, limit=12),
    }

# ----- Tabs: Macro (Core) | Markets | Regimes & Bands | Fiscal | Scenarios -----
tab_macro, tab_markets, tab_regimes, tab_fiscal, tab_scenarios = st.tabs(
    ["Macro (Core)", "Markets", "Regimes & Bands", "Fiscal", "Scenarios"])

def _col(df: pd.DataFrame, col: str) -> pd.Series | None:
    """A column's observations (frames aren't forward-filled), or None if missing."""
    return df[col].dropna() if not df.empty and col in df.columns else None


def _yoy(series: pd.Series | None) -> pd.Series | None:
    return change_over(series) if series is not None else None


def _card(label: str, series: pd.Series | None, fmt, higher_is_worse: bool, change: str | None = "pct"):
    """Model-input card spec: latest value (formatted by `fmt`), its 1-year change in `change` units
    (see _change_text), and the series for its as-of date."""
    if series is None or series.dropna().empty:
        return None
    s = series.dropna()
    return (label, fmt(s.iloc[-1]), _change_text(s, change), higher_is_worse, s)


def _input_group(title: str, items: list) -> None:
    items = [i for i in items if i is not None]
    if items:
        st.markdown(f"**{title}**")
        _model_input_cards(items)


def _chart_card(title: str, about: str, fig, key: str, png_name: str, missing: str, footer: str = "",
                shade: bool = True) -> None:
    """Chart tile for the grid: title, chart (with recession shading, unless its x axis isn't dates), optional footer, PNG export, collapsed description."""
    st.subheader(title, anchor=False)
    if fig is None:
        st.info(missing)
        return
    _plot(fig, key, shade_recessions=shade, describe=not footer)
    if footer:
        st.caption(footer)
    _png_export(fig, png_name, key)
    with st.expander("About this chart"):
        st.markdown(about)


def _chart_grid(cards: list[dict]) -> None:
    """Two charts per row on wide screens (Streamlit stacks columns on narrow ones)."""
    for i in range(0, len(cards), 2):
        cols = st.columns(2, gap="large")
        for col, card in zip(cols, cards[i:i + 2]):
            with col:
                _chart_card(**card)


with tab_macro:
    st.header("Model Inputs", anchor=False)
    _pct2 = lambda v: f"{v:.2f}%"
    _pct1 = lambda v: f"{v:.1f}%"
    _mi = model_input_series.get
    _input_group("Rates & inflation", [
        _card("Fed Funds Rate", _col(val_df, "FEDFUNDS"), _pct2, True, change="bp"),
        _card("2Y Treasury", _mi("DGS2"), _pct2, True, change="bp"),
        _card("10Y Treasury", _col(yield_df, "DGS10"), _pct2, True, change="bp"),
        _card("CPI YoY", _yoy(_col(risk_full, "INFLATION")), _pct1, True, change="pp"),
        _card("Core CPI YoY", _yoy(_mi("CPILFESL")), _pct1, True, change="pp"),
        _card("10Y Breakeven", _mi("T10YIE"), _pct2, True, change="bp"),
        _card("10Y Term Premium", _mi("THREEFYTP10"), _pct2, True, change="bp"),
        _card("30Y Mortgage", _mi("MORTGAGE30US"), _pct2, True, change="bp"),
    ])
    _input_group("Growth & labor", [
        _card("Real GDP YoY", _yoy(_col(risk_full, "GDP")), _pct1, False, change=None),
        _card("Unemployment", _col(risk_full, "UNEMPLOYMENT"), _pct1, True, change="pp"),
        _card("Sahm Rule", _mi("SAHMREALTIME"), lambda v: f"{v:.2f} pp", True, change=None),
        _card("Initial Claims", _mi("ICSA"), lambda v: f"{v:,.0f}", True),
        _card("Building Permits", _mi("PERMIT"), lambda v: f"{v:,.0f}K", False),  # thousands, annualized
    ])
    _input_group("Liquidity & credit", [
        _card("Fed Balance Sheet", _col(liquidity_df, "WALCL"), lambda v: f"${v/1e6:.2f}T", False),  # millions USD
        _card("Net Liquidity", net_liquidity_series, lambda v: f"${v/1e6:.2f}T", False),
        _card("Liquidity YoY", liquidity_yoy_series, _pct1, False, change="pp"),
        _card("HY OAS", _col(risk_df, "CREDIT_STRESS"), _pct2, True, change="bp"),
        _card("IG OAS", _mi("BAMLC0A0CM"), _pct2, True, change="bp"),
        _card("NFCI", _col(risk_df, "CREDIT_TIGHTENING"), lambda v: f"{v:.3f}", True, change="pts"),
        _card("Lending Standards", _mi("DRTSCILM"), lambda v: f"{v:+.1f}%", True, change="pp"),  # net % of banks tightening
    ])
    _input_group("Market stress & breadth", [
        _card("VIX", _mi("VIXCLS"), lambda v: f"{v:.1f}", True),
        _card("Broad Dollar", _mi("DTWEXBGS"), lambda v: f"{v:.1f}", True),  # strong dollar tightens global conditions
        _card("Copper/Gold ×1000", _col(market_ratios_full, "Copper/Gold"), lambda v: f"{v * 1000:.2f}", False),
        _card("Equal/Cap S&P", _col(market_ratios_full, "Equal/Cap S&P"), lambda v: f"{v:.3f}", False),
    ])
    st.divider()
    st.header("Charts", anchor=False)

    _latest_thermo = thermo_series.iloc[-1] if not thermo_series.empty else None
    macro_cards = [
        dict(
            title="Global Liquidity",
            about="Fed balance sheet (WALCL) year-over-year change. Rising liquidity tends to support asset prices; "
                  "falling liquidity can tighten financial conditions.",
            fig=build_liquidity_chart(liquidity_full, show_event_markers=show_event_markers, display_start=obs_start),
            key="liquidity", png_name="01_global_liquidity.png",
            missing="Not enough liquidity data. Check FRED series WALCL.",
        ),
        dict(
            title="Net Liquidity",
            about="Fed balance sheet minus cash parked at the Treasury (TGA) and in the Fed's overnight reverse repo "
                  "facility — closer to the liquidity actually reaching markets.",
            fig=build_net_liquidity_chart(liquidity_full, show_event_markers=show_event_markers, display_start=obs_start),
            key="net_liquidity", png_name="01b_net_liquidity.png",
            missing="Not enough data for net liquidity. FRED series WALCL, WTREGEN and RRPONTSYD required.",
        ),
        dict(
            title="Stock Market Pressure",
            about="How much pressure the economy is placing on stock prices: `(S&P 500 / unemployment²) × CPI inflation (YoY) × Fed funds / M2`. "
                  "100 = the average over the selected lookback. Higher values mean more pressure on valuations; lower values tend to support stocks.",
            fig=build_valuation_chart(val_full, overlay_series=overlay_val, show_event_markers=show_event_markers, display_start=obs_start),
            key="vpi", png_name="02_stock_market_pressure.png",
            missing="Not enough valuation data. Check FRED_API_KEY and series availability.",
        ),
        dict(
            title="Economic Risk Index",
            about="Average of six risk pillars, each a 3-year z-score oriented so higher = worse: real GDP growth, "
                  "the 1-year change in unemployment, CPI inflation, financial conditions (NFCI), Fed balance-sheet growth "
                  "and the Baa corporate bond spread. The ROC line is the 1-month change — sharp rises often precede market stress.",
            fig=build_macro_risk_chart(risk_df, overlay_series=overlay_risk, show_event_markers=show_event_markers, composite=composite_series),
            key="macro_risk", png_name="03_economic_risk_index.png",
            missing="Not enough macro risk data.",
        ),
        dict(
            title="Yield Curve + Momentum",
            about="10Y – 3M Treasury spread (20-day average, gold) and 10Y – 2Y (green), with 90-day momentum. "
                  "When short rates rise above long rates (inversion, shaded red) it has historically signaled rising recession risk.",
            fig=build_yield_curve_chart(yield_df, show_10y_3m_lines=show_10y_3m_lines, show_event_markers=show_event_markers),
            key="yield", png_name="04_yield_curve_10y_3m.png",
            missing="Not enough yield curve data. Check FRED series DGS10 and DGS3MO.",
        ),
        dict(
            title="Financial Conditions (NFCI)",
            about="Chicago Fed National Financial Conditions Index. Positive = tighter than average (more stress); "
                  "negative = looser (more support for risk assets).",
            fig=build_fci_chart(risk_df, show_ma=True, show_event_markers=show_event_markers),
            key="fci", png_name="05_financial_conditions_index.png",
            missing="Not enough data for Financial Conditions Index. NFCI (FRED) required.",
        ),
        dict(
            title="Credit Spreads",
            about="ICE BofA option-adjusted spreads for high-yield (red) and investment-grade (blue) corporate bonds. "
                  f"Rising spreads mean credit is getting more expensive. HY reference lines: below {config.HY_OAS_MODERATE:g}% "
                  f"low stress, {config.HY_OAS_HIGH:g}% and up high stress.",
            fig=build_credit_spreads_chart(risk_df, show_event_markers=show_event_markers, ig_series=_mi("BAMLC0A0CM")),
            key="credit", png_name="06_credit_spreads.png",
            missing="Not enough data for Credit Spreads. BAMLH0A0HYM2 (FRED) required.",
        ),
        dict(
            title="Market Risk Level (0–100)",
            about="10-year percentile of the Economic Risk Index: where today's reading sits relative to the last 10 years. "
                  "Lines mark the zone boundaries (Very Low → Extreme) used across the dashboard.",
            fig=build_thermostat_chart(risk_df, overlay_series=overlay_risk, show_event_markers=show_event_markers, thermo=thermo_series),
            key="thermo", png_name="07_market_risk_level.png",
            missing="Requires macro risk data.",
            footer=f"Current: {_latest_thermo:.0f}/100 — {risk_zone(_latest_thermo)}" if _latest_thermo is not None else "",
        ),
    ]
    _chart_grid(macro_cards)

with tab_markets:
    st.header("Model Inputs", anchor=False)
    _sp500 = val_df["SP500"].dropna() if not val_df.empty and "SP500" in val_df.columns else pd.Series(dtype=float)
    _wti = oil_df["DCOILWTICO"].dropna() if not oil_df.empty and "DCOILWTICO" in oil_df.columns else pd.Series(dtype=float)
    _market_inputs = []
    if btc_snapshot and btc_snapshot.get("price") is not None:
        _market_inputs.append(("Bitcoin Price", f"${btc_snapshot['price']:,.0f}", btc_snapshot.get("roc52w"), False))
    for ma in ["wma50", "wma100", "wma200", "wma300"]:
        if btc_snapshot and btc_snapshot.get(ma) is not None:
            _market_inputs.append((f"BTC {ma.upper()}", f"${btc_snapshot[ma]:,.0f}", None, False))
    if not _sp500.empty:
        _market_inputs.append(("S&P 500", f"{_sp500.iloc[-1]:,.0f}", _roc_1y(_sp500), False))
    if not _wti.empty:
        _market_inputs.append(("WTI Oil", f"${_wti.iloc[-1]:.2f}", _roc_1y(_wti), False))
    _model_input_cards(_market_inputs)
    st.header("Today's Snapshot", anchor=False)
    # BTC strip
    if btc_snapshot and btc_snapshot.get("price") is not None:
        st.caption("**BTC**")
        r1, r2, r3, r4, r5 = st.columns(5)
        with r1:
            st.metric("BTC Price", f"${btc_snapshot['price']:,.0f}" if btc_snapshot.get("price") else "—")
            for k in ["wma50", "wma100", "wma200", "wma300"]:
                v = btc_snapshot.get(k)
                st.caption(f"{k}: ${v:,.0f}" if v is not None else f"{k}: —")
        with r2:
            st.metric("Balanced (proxy)", f"${btc_snapshot['balanced_price']:,.0f}" if btc_snapshot.get("balanced_price") else "—")
            st.metric("Terminal (proxy)", f"${btc_snapshot['terminal_price']:,.0f}" if btc_snapshot.get("terminal_price") else "—")
        with r3:
            for label, key in [("1W", "roc1w"), ("4W", "roc4w"), ("12W", "roc12w"), ("52W", "roc52w")]:
                v = btc_snapshot.get(key)
                st.metric(f"ROC {label}", f"{v:.1f}%" if v is not None else "—")
        with r4:
            v200 = btc_snapshot.get("dist_200wma_pct")
            v300 = btc_snapshot.get("dist_300wma_pct")
            st.metric("Dist 200WMA", f"{v200:.1f}%" if v200 is not None else "—")
            st.metric("Dist 300WMA", f"{v300:.1f}%" if v300 is not None else "—")
        with r5:
            st.caption("WMAs = weighted moving avg (weekly)")
    # Oil snapshot
    if oil_snapshot:
        st.caption("**Oil (WTI)**")
        o1, o2, o3 = st.columns(3)
        with o1:
            st.metric("WTI Spot", f"${oil_snapshot.get('price', 0):.2f}" if oil_snapshot.get("price") is not None else "—")
        with o2:
            v = oil_snapshot.get("roc4w")
            st.metric("4W ROC", f"{v:.1f}%" if v is not None else "—")
        with o3:
            v = oil_snapshot.get("roc52w")
            st.metric("52W ROC", f"{v:.1f}%" if v is not None else "—")
    st.divider()

    st.header("Oil (WTI)", anchor=False)
    st.markdown(
        '<p class="section-desc">WTI spot price (FRED DCOILWTICO). Use toggles for log scale, YoY % change, and CPI YoY overlay.</p>',
        unsafe_allow_html=True,
    )
    fig_oil = build_oil_chart(
        oil_df,
        log_scale=oil_log_scale,
        show_yoy=oil_show_yoy,
        cpi_series=cpi_series if oil_show_cpi else None,
        show_event_markers=show_event_markers,
    )
    if fig_oil is not None:
        _plot(fig_oil, "oil")
    else:
        st.info("Not enough oil data. Check FRED DCOILWTICO and API key.")

    st.header("Bitcoin (BTC/USD)", anchor=False)
    st.markdown(
        '<p class="section-desc">Bitcoin price from FRED (CBBTCUSD) or Yahoo Finance. Overlays: Liquidity YoY (WALCL), 10Y TIPS real yield.</p>',
        unsafe_allow_html=True,
    )
    fig_btc = build_bitcoin_chart(
        btc_display,
        log_scale=btc_log_scale,
        liquidity_yoy_series=liquidity_yoy_series if btc_show_liquidity else None,
        real_yield_series=real_yield_series if btc_show_real_yield else None,
        show_event_markers=show_event_markers,
    )
    if fig_btc is not None:
        _plot(fig_btc, "btc")
    else:
        st.info("Not enough Bitcoin data. Try FRED CBBTCUSD or Yahoo BTC-USD.")

    st.header("Bitcoin Rainbow (Log Regression Bands)", anchor=False)
    st.markdown(
        '<p class="section-desc">Log regression bands (full history); display follows lookback. Balanced = midline; Terminal = lower band (proxy).</p>',
        unsafe_allow_html=True,
    )
    fig_rainbow = build_btc_rainbow_chart(
        btc_series,
        display_start=obs_start,
        log_scale=btc_log_scale,
    )
    if fig_rainbow is not None:
        _plot(fig_rainbow, "btc_rainbow")
    else:
        st.info("Not enough BTC history for Rainbow (need 30+ points).")

    st.header("Bitcoin Cycle Regression Model", anchor=False)
    st.markdown(
        '<p class="section-desc">Fits the historical pattern of BTC bear-market losses and bull-market gains '
        'across completed 4-year halving cycles, then projects the current cycle using those fits. '
        '<strong>n=3 completed cycles — treat as a scenario anchor, not a forecast.</strong></p>',
        unsafe_allow_html=True,
    )
    if btc_cycle_snapshot:
        cc1, cc2, cc3, cc4 = st.columns(4)
        with cc1:
            dd = btc_cycle_snapshot.get("drawdown_from_top_pct")
            _metric_note("Drawdown from cycle top", f"{dd:.1f}%" if dd is not None else "—", f"Top: ${btc_cycle_snapshot.get('top_price', 0):,.0f}")
        with cc2:
            lo = btc_cycle_snapshot.get("projected_bottom_low")
            hi = btc_cycle_snapshot.get("projected_bottom_high")
            _metric_note("Model 1: projected bottom (band)", f"${lo:,.0f}–${hi:,.0f}" if lo is not None and hi is not None else "—", "±1σ, Model 1")
        with cc3:
            days = btc_cycle_snapshot.get("days_since_top")
            dmin = btc_cycle_snapshot.get("historical_bear_duration_min_days")
            dmax = btc_cycle_snapshot.get("historical_bear_duration_max_days")
            hist_str = f"Historical range: {dmin}–{dmax}d" if dmin is not None else ""
            _metric_note("Days since cycle top", f"{days:,}" if days is not None else "—", hist_str)
        with cc4:
            div = btc_cycle_snapshot.get("bull_divergence_pct")
            actual_m = btc_cycle_snapshot.get("bull_actual_multiple")
            _metric_note("Model 2: bull-gain divergence", f"{div:+.0f}%" if div is not None else "—", f"Actual {actual_m:.1f}x vs. model" if actual_m is not None else "")
        st.caption(
            "Model 1 (bear loss): linear regression on cycles 1–3 loss %. "
            "Model 2 (bull gain): log-linear regression on cycles 1–3 multiple (bottom→top is multiplicative, not additive). "
            "Cycle 4's actual bull multiple diverged well above the Model 2 projection — plausibly a structurally "
            "different buyer base (spot ETF inflows since Jan 2024) rather than a pure retail speculative cycle."
        )
    else:
        st.info("Need current BTC price for the cycle tracker.")

    fig_btc_cycle_loss = build_btc_cycle_loss_chart(
        btc_cycle_history, btc_cycle_snapshot.get("bear_model", {}), btc_cycle_snapshot.get("cycle_number", 4)
    )
    if fig_btc_cycle_loss is not None:
        _plot(fig_btc_cycle_loss, "btc_cycle_loss", shade_recessions=False)

    fig_btc_cycle_multiple = build_btc_cycle_multiple_chart(
        btc_cycle_history,
        btc_cycle_snapshot.get("bull_model", {}),
        btc_cycle_snapshot.get("cycle_number", 4),
        actual_current_multiple=btc_cycle_snapshot.get("bull_actual_multiple"),
    )
    if fig_btc_cycle_multiple is not None:
        _plot(fig_btc_cycle_multiple, "btc_cycle_multiple", shade_recessions=False)

    st.header("Growth & Breadth", anchor=False)
    st.markdown(
        '<p class="section-desc"><b>Copper/Gold</b> rises when industrial demand (growth) outpaces demand for safety. '
        '<b>Equal/Cap S&P</b> (RSP/SPY) rises when the average stock beats the index heavyweights — broad, healthy '
        'participation; falling means a narrow, top-heavy market. Both rebased so 100 = the lookback average.</p>',
        unsafe_allow_html=True,
    )
    fig_ratios = build_market_ratios_chart(market_ratios_full, display_start=obs_start)
    if fig_ratios is not None:
        _plot(fig_ratios, "market_ratios")
    else:
        st.info("Copper/Gold and RSP/SPY data unavailable (Yahoo Finance).")

with tab_regimes:
    st.header("Model Inputs", anchor=False)
    _spread_series = yield_df["DGS10"].sub(yield_df["DGS3MO"]).dropna() if not yield_df.empty and "DGS10" in yield_df.columns and "DGS3MO" in yield_df.columns else None
    _model_input_cards([c for c in [
        _card("Market Risk Score", thermo_series, lambda v: f"{v:.0f}/100", True, change="pts"),
        _card("Liquidity YoY", liquidity_yoy_series, lambda v: f"{v:.1f}%", False, change="pp"),
        _card("Yield Curve (10Y–3M)", _spread_series, lambda v: f"{v:.2f}%", False, change="bp"),  # steeper = better
        _card("Credit Spread", _col(risk_df, "CREDIT_STRESS"), lambda v: f"{v:.2f}%", True, change="bp"),
        _card("NFCI", _col(risk_df, "CREDIT_TIGHTENING"), lambda v: f"{v:.3f}", True, change="pts"),
    ] if c is not None])
    st.header("Macro Risk Bands", anchor=False)
    st.markdown(
        "Macro Risk Bands use the Market Risk Level (0–100) to shade each chart by regime. "
        "Green/blue = lower risk (opportunity); yellow/orange/red = higher risk (caution)."
    )
    sp500_series = val_df["SP500"].dropna() if not val_df.empty and "SP500" in val_df.columns else pd.Series(dtype=float)
    if not sp500_series.empty and not thermo_series.empty:
        st.subheader("S&P 500 with risk bands", anchor=False)
        st.caption("Background color shows macro risk zone over time. Price (white line) on top.")
        fig_bands_spx = build_bands_chart(sp500_series, thermo_series, "S&P 500 — Macro Risk Bands", show_event_markers=show_event_markers, log_scale=spx_log_scale)
        if fig_bands_spx is not None:
            _plot(fig_bands_spx, "bands_spx", shade_recessions=False)
    else:
        st.info("Need valuation and risk data for S&P 500 bands.")

    if not btc_display.empty and not thermo_series.empty:
        st.subheader("Bitcoin with risk bands", anchor=False)
        st.caption("BTC price with same macro risk zone shading.")
        fig_bands_btc = build_bands_chart(btc_display, thermo_series, "Bitcoin — Macro Risk Bands", show_event_markers=show_event_markers)
        if fig_bands_btc is not None:
            _plot(fig_bands_btc, "bands_btc", shade_recessions=False)
    else:
        st.info("Need Bitcoin and risk data for bands.")

    oil_price_series = oil_df["DCOILWTICO"].dropna() if not oil_df.empty and "DCOILWTICO" in oil_df.columns else pd.Series(dtype=float)
    if not oil_price_series.empty and not thermo_series.empty:
        st.subheader("Oil (WTI) with risk bands", anchor=False)
        st.caption("Oil price with macro risk zone shading.")
        fig_bands_oil = build_bands_chart(oil_price_series, thermo_series, "WTI Oil — Macro Risk Bands", show_event_markers=show_event_markers)
        if fig_bands_oil is not None:
            _plot(fig_bands_oil, "bands_oil", shade_recessions=False)
    else:
        st.info("Need oil and risk data for bands.")

    st.subheader("Historical Bear Markets — S&P 500 / NASDAQ", anchor=False)
    st.markdown(
        '<p class="section-desc">Descriptive reference, not a forecast: unlike Bitcoin\'s halving-driven 4-year cycle, '
        'equity bear markets have no fixed structural cadence (past declines have run from ~1 month to ~30 months), '
        'so this shows what past drawdowns actually looked like rather than projecting a bottom.</p>',
        unsafe_allow_html=True,
    )
    for label in config.EQUITY_CYCLE_TICKERS:
        series = equity_cycle_series.get(label, pd.Series(dtype=float))
        events = equity_bear_events.get(label, pd.DataFrame())
        snap = equity_drawdown_snapshot.get(label, {})
        if series.empty:
            st.info(f"Could not load history for {label}.")
            continue
        st.markdown(f"**{label}**")
        e1, e2, e3 = st.columns(3)
        with e1:
            dd = snap.get("drawdown_pct")
            _metric_note("Drawdown from all-time high", f"{dd:.1f}%" if dd is not None else "—", "Bear market" if snap.get("is_bear_market") else "")
        with e2:
            ath = snap.get("ath_price")
            ath_date = snap.get("ath_date")
            _metric_note("All-time high", f"{ath:,.0f}" if ath is not None else "—", ath_date.strftime("%Y-%m-%d") if ath_date is not None else "")
        with e3:
            n_events = len(events) if events is not None else 0
            _metric_note("Bear markets on record (≥20%)", f"{n_events}", "since full history")
        fig_drawdown = build_equity_drawdown_chart(series, events, f"{label} — Price with Historical Bear Markets Shaded")
        if fig_drawdown is not None:
            _plot(fig_drawdown, f"drawdown_{label}", shade_recessions=False)
        if events is not None and not events.empty:
            disp = events.copy()
            disp["peak_date"] = pd.to_datetime(disp["peak_date"]).dt.strftime("%Y-%m-%d")
            disp["trough_date"] = pd.to_datetime(disp["trough_date"]).dt.strftime("%Y-%m-%d")
            disp["recovery_date"] = pd.to_datetime(disp["recovery_date"]).dt.strftime("%Y-%m-%d")
            disp["loss_pct"] = disp["loss_pct"].map(lambda v: f"{v:.1f}%")
            disp["decline_days"] = disp["decline_days"].map(lambda v: f"{v:,}")
            disp = disp[["peak_date", "trough_date", "loss_pct", "decline_days", "recovery_date", "in_progress"]]
            disp.columns = ["Peak", "Trough", "Loss %", "Decline (days)", "Recovered", "In progress"]
            st.dataframe(disp, width="stretch", hide_index=True)
        st.divider()

    st.subheader(last_chart_header, anchor=False)
    st.markdown(f'<p class="section-desc">{last_chart_desc}</p>', unsafe_allow_html=True)
    if fig4 is not None:
        _plot(fig4, "rotation")
        _png_export(fig4, "08_rotation_ladder.png", "rot")
    else:
        st.info("Chart data could not be loaded. Try \"Use FRED-only for final chart\" if Yahoo fails.")

with tab_fiscal:
    st.header("Model Inputs", anchor=False)
    _def_pct = fiscal_df["DEFICIT_PCT_GDP"].dropna() if not fiscal_df.empty and "DEFICIT_PCT_GDP" in fiscal_df.columns else pd.Series(dtype=float)
    _debt_pct = fiscal_df["DEBT_PCT_GDP"].dropna() if not fiscal_df.empty and "DEBT_PCT_GDP" in fiscal_df.columns else pd.Series(dtype=float)
    _interest = fiscal_df["INTEREST"].dropna() if not fiscal_df.empty and "INTEREST" in fiscal_df.columns else pd.Series(dtype=float)
    _int_pct = fiscal_df["INTEREST_PCT_GDP"].dropna() if not fiscal_df.empty and "INTEREST_PCT_GDP" in fiscal_df.columns else pd.Series(dtype=float)
    _model_input_cards([c for c in [
        _card("Annual Deficit % GDP", _def_pct, lambda v: f"{v:.2f}%", True, change="pp"),
        _card("Debt-to-GDP", _debt_pct, lambda v: f"{v:.1f}%", True, change="pp"),
        _card("Interest Payments ($B)", _interest, lambda v: f"{v:,.1f}", True, change="pct"),
        _card("Interest % GDP", _int_pct, lambda v: f"{v:.2f}%", True, change="pp"),
    ] if c is not None])
    st.divider()
    st.header("Charts", anchor=False)

    _chart_grid([
        dict(
            title="Annual Deficit (% of GDP)",
            about="How much the federal government spends beyond its income, relative to the size of the economy. "
                  "Higher values mean larger fiscal imbalances.",
            fig=build_deficit_pct_gdp_chart(fiscal_df, show_event_markers=show_event_markers),
            key="fiscal_deficit", png_name="fiscal_deficit_pct_gdp.png",
            missing="Not enough fiscal data. Check FRED series FYFSGDA188S (Surplus/Deficit as % GDP).",
        ),
        dict(
            title="Federal Debt-to-GDP",
            about="Federal debt held by the public (it leaves out what the government owes its own trust funds) relative to the economy. Rising levels suggest the debt burden is getting harder to manage.",
            fig=build_debt_to_gdp_chart(fiscal_df, show_event_markers=show_event_markers),
            key="fiscal_debt", png_name="fiscal_debt_to_gdp.png",
            missing="Not enough fiscal data. Check FRED series FYGFGDQ188S (Debt % GDP).",
        ),
        dict(
            title="Interest Burden (% of GDP)",
            about="Total federal interest payments as a share of GDP. This is higher than the net interest figure in budget reports, which subtracts interest the government receives. Rising values reduce fiscal flexibility and raise long-term risk.",
            fig=build_interest_burden_chart(fiscal_df, show_event_markers=show_event_markers),
            key="fiscal_interest", png_name="fiscal_interest_burden.png",
            missing="Not enough fiscal data. Check FRED series A091RC1Q027SBEA (interest payments) and GDP.",
        ),
    ])

def _fed_odds_section(view: FedOdds, model: dict | None) -> None:
    ages = []
    if view.futures_date is not None:
        ages.append(f"Futures prices: close of {view.futures_date:%b} {view.futures_date.day}")
    if view.kalshi_time is not None:
        hours = (pd.Timestamp.now(tz="UTC") - view.kalshi_time).total_seconds() / 3600
        ages.append(f"Kalshi quotes: {hours:.0f} hours old" if hours < 48 else f"Kalshi quotes: {hours / 24:.0f} days old")
    if ages:
        st.caption(" · ".join(ages))
    for note in view.notes:
        st.info(_md(note))
    apart = [f"{d:%b} {d.day}" for d in view.odds if view.disagree(d)]
    if apart:
        st.warning(f"Sources disagree: futures and Kalshi differ by more than {100 * config.FED_ODDS_MAX_GAP:.0f} points on at "
                   f"least one outcome for {', '.join(apart)}.")

    odds = {d: dict(sources) for d, sources in view.odds.items()}
    if model and fed_model.MODEL in model["made"]:
        odds[model["decision"]] = {**odds.get(model["decision"], {}), fed_model.MODEL: model["made"][fed_model.MODEL]["odds"]}
        odds = dict(sorted(odds.items()))
        if not model["beats_rules"]:
            st.info("The model did not beat every simple rule throughout its backtest, so use its odds as context only. The scores are under Scorecard.")
    else:
        st.info("The Fed model has no odds right now: one of its inputs hasn't been saved yet, or has no recent reading.")
    if not odds:
        return
    decisions = list(odds)
    left, right = st.columns(2, gap="large")
    decision = left.selectbox("Decision", decisions, format_func=lambda d: f"{d:%b} {d.day}, {d.year}", key="fed_decision")
    first = next(iter(odds[decision].values()))
    outcome = right.selectbox("Outcome", OUTCOMES, index=OUTCOMES.index(max(OUTCOMES, key=first.get)),
                              format_func=str.capitalize, key=f"fed_outcome_{decision:%Y%m%d}")
    title = f"Odds of {outcome}, {decision:%b} {decision.day}"
    history = {s: odds_history(view, s, decision, outcome) for s in (FUTURES, KALSHI)}
    latest = [f"{source} {100 * h.iloc[-1]:.0f}% on {h.index[-1]:%b} {h.index[-1].day}" for source, h in history.items() if len(h)]
    _chart_grid([
        dict(
            title="Odds of Each Fed Decision",
            about="**Futures:** each monthly Fed funds contract settles on that month's average rate, so all the months are "
                  "solved together for the rate after each decision. The expected move is then split between the two nearest "
                  "quarter-point steps. This assumes investors ask for no extra return for risk, and that only those two outcomes are possible, "
                  "so small chances of other moves show as zero.\n\n"
                  "**Kalshi:** the middle of each market's bid and ask, scaled so the five outcomes add up to 100%.\n\n"
                  "**Model:** next decision only. It uses inflation, unemployment, the last decision and stocks, and never market odds or yields. "
                  "It learned from every scheduled decision since 1994.",
            fig=build_fed_odds_chart(odds), key="fed_odds", png_name="fed_odds.png", shade=False,
            missing="No usable futures or Kalshi odds.", footer="Bars run from cuts (blue) through hold (gray) to hikes (red).",
        ),
        dict(
            title=title,
            about="How this outcome's odds have moved over the last 90 days. Kalshi starts on the first day quotes were saved. "
                  "Days with no usable quote are left out.",
            fig=build_fed_history_chart(history, title), footer="Latest: " + ", ".join(latest) if latest else "",
            key="fed_history", png_name="fed_odds_history.png", missing="No history for this outcome yet.",
        ),
    ])
    with st.expander("All odds"):
        percent = {o: st.column_config.NumberColumn(o.capitalize(), format="%.0f%%") for o in OUTCOMES}
        st.dataframe(odds_table(FedOdds(odds, view.history)), hide_index=True, width="stretch", column_config={
            **percent, "Hold, 1-week change": st.column_config.NumberColumn(format="%+.0f pts"),
            "Raw sum": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Raw sum is the total of Kalshi's midpoints before scaling to 100%. \"Kalshi rate levels\" is a cross-check "
                   "for the next decision, from Kalshi's separate markets on how high the rate will be.")


def _find_gaps(view: FedOdds | None, model: dict | None) -> tuple[pd.DataFrame | None, str]:
    """(gaps for the next decision, why nothing can be flagged). None if there is nothing to compare."""
    if not view or not model or fed_model.MODEL not in model["made"]:
        return None, "Gaps need the Fed model's odds, which aren't available right now."
    decision = model["decision"]
    if decision not in view.quotes:
        return None, f"Kalshi has no usable quotes for {decision:%b} {decision.day}, so there is nothing to compare."
    problem = "" if FUTURES in view.odds[decision] else "There are no futures odds to check Kalshi against, so nothing is flagged."
    if view.disagree(decision):
        problem = "Futures and Kalshi disagree about this decision, so nothing is flagged."
    return gaps.gap_table(model["made"][fed_model.MODEL]["odds"], view.quotes[decision], not problem), problem


def _gaps_section(found: pd.DataFrame | None, problem: str, model: dict | None, proven: bool) -> None:
    if problem:
        st.info(problem)
    if found is None:
        return
    decision, flagged = model["decision"], found[found["flag"]]
    label = "" if proven else f"**{scorecard.UNPROVEN}.** "
    if len(flagged):
        st.warning(_md(label + f"{decision:%b} {decision.day}: " + "; ".join(
            f"{g.outcome}, {g.side} side, {100 * g.edge:.1f} cents per $1 contract after costs" for g in flagged.itertuples()) + "."))
    elif not problem:
        st.caption(f"No gap of {100 * config.GAP_MIN_EDGE:.0f} cents or more for {decision:%b} {decision.day}.")
    table = found.assign(outcome=found["outcome"].str.capitalize(), side=found["side"].str.capitalize(), edge=100 * found["edge"],
                         flag=found["flag"].map({True: "Flag" if proven else scorecard.UNPROVEN, False: ""}),
                         **{c: 100 * found[c] for c in ("model", "market", "blend")})
    percent = {c: st.column_config.NumberColumn(name, format="%.1f%%") for c, name in (("model", "Model"), ("market", "Kalshi"), ("blend", "Blend"))}
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "outcome": "Outcome", **percent, "side": "Better side", "flag": "Result",
        "edge": st.column_config.NumberColumn("After costs (cents)", format="%+.1f")})
    weight = 100 * config.GAP_MODEL_WEIGHT
    st.caption(f"The blend is {weight:.0f}% model and {100 - weight:.0f}% Kalshi. After costs is what a {_md('$1')} contract would gain on average if the blend were "
               "right, after the spread and fee. Kalshi rounds fees up, so small orders cost a little more. This is a tracking experiment, not a "
               "suggestion to trade.")


def _score_columns() -> dict:
    return {"method": "Method", "meetings": "Meetings", "brier": st.column_config.NumberColumn("Brier score", format="%.3f"),
            "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f")}


def _calibration_table(rows: pd.DataFrame) -> None:
    st.dataframe(scorecard.calibration(rows[list(OUTCOMES)].to_numpy(), rows["outcome"].to_numpy()), hide_index=True, width="stretch", column_config={
        "range": "Odds given", "said": st.column_config.NumberColumn("Average odds", format="%.0f%%"),
        "happened": st.column_config.NumberColumn("How often it happened", format="%.0f%%"), "count": "Forecasts"})


def _scorecard_section(log_view: dict | None, model: dict | None, status: scorecard.Gate | None) -> None:
    st.subheader("Live Forecasts", anchor=False)
    if log_view is None:
        st.info("The forecast log could not be read.")
    else:
        forecasts, scored = log_view["forecasts"], log_view["scored"]
        saved = int((forecasts["status"] == "ok").sum())
        cols = st.columns(3)
        with cols[0]:
            _metric_note("Forecasts saved", str(saved), "30, 7 and 1 days before each decision")
        with cols[1]:
            _metric_note("Missed", str(len(forecasts) - saved), "PC off or a source down; never filled in later")
        with cols[2]:
            _metric_note("Meetings toward proof", f"{status.meetings} of {config.GATE_MEETINGS}", "Model and Kalshi both scored 7 days ahead")
        if scored.empty:
            st.info("No forecast has been scored yet. Scores appear the day after a decision that has saved forecasts.")
        else:
            st.dataframe(scorecard.live_table(scored), hide_index=True, width="stretch", column_config={
                "horizon": "Days ahead", **_score_columns(), "skill": st.column_config.NumberColumn("Skill vs. Kalshi", format="%+.2f")})
            week = scored[(scored["horizon"] == config.GATE_HORIZON) & (scored["method"] == fed_model.MODEL)]
            if len(week):
                with st.expander("Live calibration of the model, 7 days ahead"):
                    _calibration_table(week)
        if not np.isnan(status.low):
            st.caption(f"Kalshi's score minus the model's, 7 days ahead: 90% range {status.low:+.3f} to {status.high:+.3f}. Above 0 favors the model.")
        st.caption(f"The \"Unproven\" label comes off only after {config.GATE_MEETINGS} live meetings, about three years, and only if "
                   "the 90% range for its lead over Kalshi is entirely above 0.")

    st.subheader("Fed Model Backtest", anchor=False)
    if not model or model["scores"].empty:
        st.info("The backtest appears after the collector has saved the model's inputs.")
    else:
        table = fed_model.backtest_table(model["scores"])
        table.insert(0, "Data", table.pop("approximate").map({True: "Approximate", False: "As first published"}))
        st.dataframe(table, hide_index=True, width="stretch", column_config=_score_columns())
        st.caption("Lower scores are better. Forecasts made 7 days ahead, from 2004 on, each using only earlier meetings and what was known then. \"Benchmark\" "
                   "adds the 2-year yield, so it partly copies the market. \"Approximate\" covers years before FRED kept the published history of normal "
                   "unemployment. This is not a record of live forecasts, and there are no old Kalshi prices to compare with.")
        with st.expander("Backtest calibration of the model"):
            _calibration_table(model["scores"][model["scores"]["method"] == fed_model.MODEL])

    st.subheader("Data Health", anchor=False)
    if log_view is None:
        return
    runs = log_view["runs"]
    main = runs[runs["job"] == "collect"]
    if main.empty:
        st.warning("The collector has never run.")
    else:
        age = pd.Timestamp.now(tz="UTC") - pd.Timestamp(main["started_at"].iloc[0])
        hours = age.total_seconds() / 3600
        text = f"Last collector run: {pd.Timestamp(main['started_at'].iloc[0]).tz_convert('America/New_York'):%b %d, %I:%M %p} ET ({hours:.0f} hours ago)."
        (st.warning if hours > 36 else st.caption)(text)
    bad = runs[runs["status"] != "ok"]
    if len(bad):
        st.warning(_md("Jobs with a problem on their last run: " + "; ".join(f"{r.job} ({r.status})" for r in bad.itertuples()) + "."))
    stale = log_view["stale"]
    if stale:
        st.warning("No recent reading: " + ", ".join(f"{sid} ({'none saved' if d is None else f'last {d:%b %d, %Y}'})" for sid, d in stale.items()) + ".")
    elif not len(bad):
        st.caption("Every saved series is up to date.")
    with st.expander("Each job's last run"):
        st.dataframe(runs.drop(columns="message"), hide_index=True, width="stretch", column_config={"job": "Job", "started_at": "Started (UTC)", "status": "Status"})


def _macro_state_section(history: pd.DataFrame) -> None:
    now = history.iloc[-1]
    if pd.isna(now["state"]):
        st.info("Today's state is missing: at least one input has no recent reading.")
        return
    cols = st.columns(4)
    with cols[0]:
        same = (history["state"] == now["state"])[::-1]
        months = int(same.cumprod().sum())
        _metric_note("Macro state", now["state"], f"{'Borderline. ' if now['borderline'] else ''}In this state for {months} month{'s' if months != 1 else ''}")
    with cols[1]:
        _metric_note("Growth score", f"{now['growth']:+.2f}", "Above 0 = stronger than usual")
    with cols[2]:
        _metric_note("Inflation score", f"{now['inflation']:+.2f}", "Above 0 = higher than usual")
    with cols[3]:
        _metric_note("Stress flag", "On" if now["stress"] else "Off", f"Credit {now['credit']:+.1f}, Sahm rule {now['sahm']:.2f}")
    with st.expander("How the macro state works"):
        st.markdown(
            "**Expansion:** growth above usual, inflation below. **Overheating:** both above. **Slowdown:** both below. "
            "**Stagflation:** growth below, inflation above.\n\n"
            "The growth score averages the 1-year changes in unemployment, building permits and jobless claims. The inflation score "
            "uses core CPI. Each compares today with all history since the data began, in standard deviations, so \"below usual\" "
            f"includes the high inflation of the 1970s and 80s. A score within {config.STATE_BORDERLINE:g} of zero is marked borderline: "
            "small changes could flip the state.\n\n"
            f"The stress flag turns on when credit spreads are {config.STRESS_CREDIT_Z:g} or more standard deviations above usual, or the Sahm "
            f"rule reaches {config.STRESS_SAHM:.2f}. The Market Risk Level on the other tabs answers a different question: how stressed markets are.")


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _analogs_section(view: dict) -> None:
    history, found, scores = view["history"], view["analogs"], view["scores"]
    if found is None:
        st.info("Not enough history, or a missing input today, so there are no similar months to show.")
        return
    if found.no_precedent:
        st.warning("No close precedent: even the most similar past month is unusually different from today. Treat everything below with extra doubt.")
    wins = analogs.beats_baselines(scores)
    weak = [str(h) for h in analogs.HORIZONS if not wins.get(h)]
    if weak:
        st.info(f"At {_join(weak)} months ahead, similar months did not predict better than both simple rules in the backtest. "
                "Use those odds as context only.")
    outcomes = analogs.later_outcomes(history, found.picks.index, equity_cycle_series.get("S&P 500"))
    now = history["state"].iloc[-1]
    rows = {"Today": pd.Series({s: float(s == now) for s in macro_state.STATES}),
            **{f"{h} months": found.odds.loc[h] for h in analogs.HORIZONS}}
    _chart_grid([
        dict(
            title="Odds of Each Macro State",
            about=f"The {len(found.picks)} past months most like today, on eight measures: growth, inflation, the real policy rate and its "
                  "recent change, the yield curve, credit spreads, oil and unemployment. The odds are how often each state followed, counting closer "
                  "matches more.",
            fig=build_state_odds_chart(rows, found.no_precedent), key="state_odds", png_name="macro_state_odds.png", shade=False,
            missing="No odds available.", footer=f"Worth about {found.effective_sample:.0f} equally weighted months.",
        ),
        dict(
            title="What Followed Similar Months",
            about="Each dot is one of the similar months, and the bar is the middle one. Yields and unemployment are changes in percentage "
                  "points; stocks and oil are percent changes. The spread matters more than the middle.",
            fig=build_outcomes_chart(outcomes, found.no_precedent), key="analog_outcomes", png_name="analog_outcomes.png", shade=False,
            missing="No later outcomes available.", footer="Dots are similar months; the white bar is the median.",
        ),
    ])
    with st.expander("The similar months"):
        table = pd.DataFrame({"Month": [f"{d:%b %Y}" for d in found.picks.index], "State then": found.picks["state"].to_numpy(),
                              "Distance": found.picks["distance"].to_numpy(), "Weight": 100 * found.picks["weight"].to_numpy()})
        for name, label in (("stocks", "S&P 500"), ("unemployment", "Unemployment")):
            if (name, 12) in outcomes:
                table[f"{label}, 12 months later"] = outcomes[name, 12].to_numpy()
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Distance": st.column_config.NumberColumn(format="%.2f"), "Weight": st.column_config.NumberColumn(format="%.0f%%"),
            "S&P 500, 12 months later": st.column_config.NumberColumn(format="%+.0f%%"),
            "Unemployment, 12 months later": st.column_config.NumberColumn(format="%+.1f pts")})
    st.subheader("Backtest", anchor=False)
    if scores.empty:
        st.info("Not enough history to test yet.")
        return
    table = scores.assign(Data=scores["approximate"].map({True: "Approximate", False: "As first published"}))
    st.dataframe(table[["Data", "horizon", "method", "brier", "log_loss", "months"]], hide_index=True, width="stretch", column_config={
        "horizon": "Months ahead", "method": "Method", "months": "Forecasts",
        "brier": st.column_config.NumberColumn("Brier score", format="%.3f"), "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f")})
    st.caption("Lower scores are better. Each past month was forecast using only what was known then. \"Approximate\" covers months before FRED "
               "began recording first-published values, so it uses today's revised numbers with a normal release delay. \"Usual next state\" is "
               "a tougher extra test: what most often followed the state at the time. Neighboring months overlap, so there are far fewer "
               "independent tests than the forecast count suggests.")


def _dollars(v: float) -> str:
    return "n/a" if pd.isna(v) else _md(f"{'-' if round(v) < 0 else ''}${abs(round(v)):,}")


@st.cache_data(ttl=3600, show_spinner=False)
def load_basket_results(folder: str, _stocks: pd.Series, stocks_through: str) -> pd.Series | None:
    """The reference basket's percent change in each scenario, for the AI explanation. It never sees the owner's positions."""
    loaded = load_stress_factors(folder, _stocks, stocks_through)
    weekly = stress.weekly_moves(loaded[0]) if loaded else pd.DataFrame()
    if len(weekly) < config.STRESS_MIN_WEEKS:
        return None
    today = pd.Timestamp.today().normalize()
    closes = stress_inputs.fresh_prices(load_private_prices(tuple(stress_inputs.REFERENCE_BASKET)), today)
    basket = stress_inputs.reference_basket(closes)
    if len(basket) < len(stress_inputs.REFERENCE_BASKET):
        return None
    scenarios, replays = stress_inputs.load_scenarios()
    result = stress.run_scenarios(basket, closes, {t: stress.fit_sensitivity(t, s, weekly) for t, s in closes.items()}, loaded[0], weekly,
                                  scenarios, replays, loaded[1], today)
    return 100 * result.totals / float(result.value.sum())


def _scenario_read() -> None:
    """The AI's explanation of this tab, or the same reading by rule if its numbers don't check out."""
    stocks, basket = equity_cycle_series.get("S&P 500"), None
    try:
        if stocks is not None and not stocks.empty:
            basket = load_basket_results(str(_folder), stocks, str(stocks.index[-1]))
    except Exception as e:
        log.warning("Reference basket failed: %s", type(e).__name__)
    made = _fed_model_view["made"].get(fed_model.MODEL) if _fed_model_view else None
    model = {"decision": _fed_model_view["decision"], "odds": made["odds"], "beats_rules": _fed_model_view["beats_rules"]} if made else None
    facts = scenario_facts.build_facts(_macro_view, _fed_view, model, _gaps_found, basket)
    if not facts:
        return
    with st.spinner("Explaining the scenarios…"):
        text, by_ai = generate_scenario_read(facts, date.today().isoformat())
    st.header("What This Page Says", anchor=False)
    st.markdown(_md(text))
    st.caption("Written by AI from this page's numbers, each checked against the source. It uses the reference basket, never your positions." if by_ai else
               "Written by rule: the AI was unavailable, or used a number that isn't on this page.")
    st.divider()


def _stress_section(folder: Path, picks: pd.DataFrame | None) -> None:
    """Holdings are shown here and go nowhere else, so nothing in this section has an export button."""
    today = pd.Timestamp.today().normalize()
    scenarios, replays = stress_inputs.load_scenarios()
    held = stress_inputs.load_holdings(folder, today)
    stocks = equity_cycle_series.get("S&P 500")
    loaded = load_stress_factors(str(folder), stocks, str(stocks.index[-1])) if stocks is not None and not stocks.empty else None
    weekly = stress.weekly_moves(loaded[0]) if loaded else pd.DataFrame()
    if len(weekly) < config.STRESS_MIN_WEEKS:
        st.info("Not enough saved market history for stress tests yet. They need a year of every factor, plus S&P 500 prices from Yahoo.")
        return
    levels, rate = loaded

    if held is None:
        st.info(f"No {stress_inputs.HOLDINGS} found, so this uses a reference basket: {_dollars(stress_inputs.REFERENCE_VALUE)} split equally "
                "between six broad funds and Bitcoin. To test your own positions, see SCHEDULE.md.")
        tickers = tuple(stress_inputs.REFERENCE_BASKET)
    else:
        positions, problems = held
        for problem in problems:
            st.warning(f"{stress_inputs.HOLDINGS}: {problem}")
        if not positions:
            st.info(f"{stress_inputs.HOLDINGS} has no usable rows.")
            return
        tickers = tuple(sorted({p.ticker for p in positions if p.kind != "cash"}))
    closes = stress_inputs.fresh_prices(load_private_prices(tickers), today) if tickers else {}
    if held is None:
        positions = stress_inputs.reference_basket(closes)
        if len(positions) < len(tickers):
            st.warning("Some of the basket has no current price and is left out.")
        if not positions:
            return
    fits = {t: stress.fit_sensitivity(t, s, weekly) for t, s in closes.items()}
    result = stress.run_scenarios(positions, closes, fits, levels, weekly, scenarios, replays, rate, today)
    unpriced = list(result.value.index[result.value.isna()])
    if unpriced:
        st.warning(f"Left out of every total, no price from the past week: {_md(', '.join(unpriced))}.")
    partial = [p for p in result.pnl.index if p not in unpriced and result.pnl.loc[p].isna().any()]
    if partial:
        st.warning(f"Left out of some totals, under a year of price history: {_md(', '.join(partial))}. Those cells show n/a.")
    worth = float(result.value.sum())
    if len(unpriced) == len(positions):
        return

    st.caption(f"Positions worth {_dollars(worth)}. Scenarios are assumptions to edit in scenarios.yaml, not forecasts. "
               f"Factor history: {weekly.index[0]:%b %Y} to {weekly.index[-1]:%b %d, %Y}.")
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Gain or Loss by Scenario", anchor=False)
        if worth > 0:
            _plot(build_scenario_chart(100 * result.totals / worth), "stress_totals", shade_recessions=False, describe=False)
            st.caption("Percent of what the positions are worth now, if everything moved at once.")
        else:
            st.info("The positions are worth zero or less in total, so there are no percentages to show.")
    with right:
        st.subheader("Simulated Results After 13 Weeks", anchor=False)
        weights = stress.analog_block_weights(weekly, picks) if picks is not None else None
        runs = {"All history": stress.simulate(positions, closes, fits, weekly, rate, today)}
        if weights is not None:
            runs["Similar months"] = stress.simulate(positions, closes, fits, weekly, rate, today, weights)
        runs = {name: run for name, run in runs.items() if run is not None}
        if runs:
            _plot(build_simulation_chart({name: run.percentiles for name, run in runs.items()}), "stress_simulation",
                  shade_recessions=False, describe=False)
            st.table(pd.DataFrame({name: {
                **{f"{q}th percentile": f"{v:+.1f}%" for q, v in run.percentiles.items()},
                f"Chance of losing over {config.SIM_BIG_LOSS:.0f}%": f"{100 * run.chance_of_big_loss:.0f}%",
                "Drawn from": f"{run.first:%b %Y} to {run.last:%b %Y}", "Different 4-week blocks": f"{run.blocks:,}",
            } for name, run in runs.items()}))
            note = f"{config.SIM_PATHS:,} random paths built from 4-week stretches of actual market moves since 2014, when Bitcoin data starts."
            if "Similar months" in runs:
                used = int((picks.index >= weekly.index[0]).sum())
                note += (f" Only {used} of the {len(picks)} similar months are recent enough to draw from, so that column rests on little "
                         "evidence.")
            st.caption(note)
        else:
            st.info("These positions can't be simulated: no usable price history, or a total worth zero or less.")

    st.subheader("Gain or Loss by Position", anchor=False)
    table = result.pnl.copy()
    table.insert(0, "Worth now", result.value)
    table.loc["Total"] = [worth, *result.totals]
    table.index = [_md(str(i)) for i in table.index]
    st.table(table.map(_dollars))
    st.table(pd.DataFrame({"Biggest contributors": {
        name: ", ".join(f"{_md(p)} {_dollars(column[p])}" for p in column.abs().sort_values(ascending=False).index[:3] if round(column[p]))
        for name, column in ((n, result.pnl[n].dropna()) for n in result.pnl)}}))
    weak = sorted(t for t, fit in fits.items() if fit is not None and fit.weak)
    if weak:
        st.warning(f"Weak fit: {_md(', '.join(weak))}. The market factors explain little of what these do, so their scenario estimates could "
                   "easily be wrong, even in direction. The dated replays use actual moves where they can.")
    estimated = {name: [p for p in result.method.index if result.method.loc[p, name] == "estimated"] for name in replays}
    notes = [f"{name}: {_md(', '.join(who))}" for name, who in estimated.items() if who]
    st.caption("The dated replays use what each position actually did" + (
        f", except those that weren't trading then, which are estimated from sensitivities. {'; '.join(notes)}." if notes else "."))

    with st.expander("What each scenario assumes"):
        units = {c: "%" if stress.FACTORS.get(c, True) else " bp" for c in stress.COLUMNS}
        st.table(pd.DataFrame({FACTOR_NAMES[c]: {name: f"{result.shocks.loc[c, name]:+.0f}{units[c]}" for name in result.shocks}
                               for c in stress.COLUMNS}))
        st.caption("Moves a scenario doesn't state are filled in with what has usually gone with the ones it does. The VIX only affects options.")
    with st.expander("How sensitive each position is"):
        rows = {}
        for t, fit in sorted(fits.items()):
            if fit is None:
                rows[_md(t)] = {**{name: "n/a" for name in FACTOR_HEADINGS.values()}, "R²": "n/a", "Fit": "Under a year of history"}
                continue
            per = {c: b * (1 if stress.FACTORS[c] else 10) for c, b in zip(stress.FACTORS, fit.beta)}
            rows[_md(t)] = {**{FACTOR_HEADINGS[c]: f"{round(v, 2) + 0.0:+.2f}%" for c, v in per.items()}, "R²": f"{fit.r2:.2f}",
                            "Fit": "Is the factor" if fit.direct else "Weak fit" if fit.weak else "OK"}
        st.table(pd.DataFrame(rows).T)
        st.caption(f"The usual move in the position for each factor move, holding the others still, over the last {config.STRESS_WEEKS} weeks. R² is "
                   f"the share of its weekly moves these factors explain. Below {config.STRESS_WEAK_R2:.2f}, don't lean on its scenario results. "
                   "Options use their underlying's sensitivities and are repriced with Black-Scholes, ignoring dividends and early exercise.")


FACTOR_NAMES = {"sp500": "S&P 500", "us2y": "2Y yield", "us10y": "10Y yield", "baa_spread": "Baa spread", "wti": "WTI oil",
                "dollar": "Dollar", "bitcoin": "Bitcoin", "vix": "VIX"}
FACTOR_HEADINGS = {c: f"{FACTOR_NAMES[c]} {'+1%' if percent else '+10 bp'}" for c, percent in stress.FACTORS.items()}


with tab_scenarios:
    _read_slot = st.container()  # filled last, once everything it explains is known
    _macro_view = _folder = _fed_view = _fed_model_view = _log_view = _gaps_found = None
    try:
        _folder = store.private_dir("MACRO_DATA_DIR")
        _macro_view = load_macro_state(str(_folder)) if _folder else None
        _macro_problem = "Macro state appears after the next run of python scripts/collect.py." if _folder else ""
    except Exception as e:
        log.warning("Macro state failed: %s", e)
        _macro_problem = "The macro state could not be calculated. See server logs."
    if _macro_view is not None or _macro_problem:
        st.header("Macro State", anchor=False)
        if _macro_view is not None:
            _macro_state_section(_macro_view["history"])
        else:
            st.info(_macro_problem)
        st.divider()

    st.header("Fed Odds", anchor=False)
    try:
        _folder = store.private_dir("MACRO_DATA_DIR")
        _fed_view = load_fed_view(str(_folder)) if _folder else None
    except Exception as e:
        log.warning("Fed odds failed: %s", e)
        st.warning("The saved market quotes could not be read. See server logs.")
    else:
        if _fed_view is not None:
            _gaps_problem = "Gaps need the Fed model's odds, which could not be calculated."
            try:
                _fed_model_view = load_fed_model(str(_folder), fed_inputs.fed_day(pd.Timestamp.now(tz="UTC")))
                _log_view = load_forecast_log(str(_folder))
                _gaps_found, _gaps_problem = _find_gaps(_fed_view, _fed_model_view)
            except Exception as e:
                log.warning("Fed model or forecast log failed: %s", e)
                st.warning("The Fed model or forecast log could not be read. See server logs.")
            _gate = scorecard.gate(_log_view["scored"]) if _log_view else None
            _fed_odds_section(_fed_view, _fed_model_view)
            st.divider()
            st.header("Gaps", anchor=False)
            _gaps_section(_gaps_found, _gaps_problem, _fed_model_view, bool(_gate and _gate.passed))
        else:
            st.info("This tab reads market quotes saved on your own computer. To set it up, set MACRO_DATA_DIR in .env to a "
                    "private folder outside this repo, then run: python scripts/collect.py (see SCHEDULE.md).")
    if _folder:
        st.divider()
        st.header("Stress Tests", anchor=False)
        try:
            _found = _macro_view["analogs"] if _macro_view else None
            _stress_section(_folder, _found.picks if _found else None)
        except ValueError as e:
            # Only our own messages about scenarios.yaml are safe to show; anything else could name a holding
            log.warning("Stress tests failed: ValueError")
            st.warning(str(e) if str(e).startswith(stress_inputs.SCENARIOS.name) else "The stress tests could not be calculated.")
        except Exception as e:
            log.warning("Stress tests failed: %s", type(e).__name__)  # never the message: it could name a holding
            st.warning("The stress tests could not be calculated. If holdings.csv is open in another program, close it and reload.")
    if _macro_view is not None:
        st.divider()
        st.header("Historical Analogs", anchor=False)
        _analogs_section(_macro_view)
    if _fed_view is not None:
        st.divider()
        st.header("Scorecard and Data Health", anchor=False)
        _scorecard_section(_log_view, _fed_model_view, _gate)
    if _folder and enable_ai:
        with _read_slot:
            _scenario_read()

# ----- PDF brief: summary page + key charts, built on demand -----
PDF_CHART_KEYS = ["net_liquidity", "macro_risk", "yield", "thermo"]

if pdf_available() and build_dashboard_pdf:
    def _pdf_export_fn(fig):
        if fig is None:
            return None
        png, _ = _png_from_json(_fig_for_pdf(fig).to_json())  # cached; None if Kaleido is unavailable
        return png

    st.divider()
    if st.button("Prepare PDF brief", key="prep_pdf"):
        st.session_state["pdf_requested"] = True
    if st.session_state.get("pdf_requested"):
        try:
            with st.spinner("Building PDF…"):
                summary = _build_pdf_summary(
                    ai_summary=(ai_result if (enable_ai and ai_result and not ai_result.get("_error")) else None),
                    macro_drivers=macro_drivers_list if include_macro_drivers else [],
                )
                cards = {c["key"]: c for c in macro_cards}
                chart_sections = [
                    {"type": "chart", "title": cards[k]["title"], "caption": cards[k]["about"], "fig": cards[k]["fig"]}
                    for k in PDF_CHART_KEYS if k in cards and cards[k]["fig"] is not None
                ]
                pdf_bytes = build_dashboard_pdf(
                    [summary] + chart_sections,
                    report_date=date.today().isoformat(),
                    lookback_label=lookback,
                    data_sources="FRED, Yahoo Finance",
                    export_fn=_pdf_export_fn,
                )
            st.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name=f"macro_intelligence_brief_{date.today().isoformat()}.pdf",
                mime="application/pdf",
                key="dl_pdf",
            )
            st.caption("Summary, What changed, and four key charts. All charts are in the dashboard above.")
        except Exception as e:
            st.caption(f"PDF could not be generated: {e}")

st.markdown("""
<div class="footer">
    Private Macro Dashboard · <a href="https://github.com/CtrlAltDelegate/macro-dashboard" target="_blank" rel="noopener">GitHub</a> · 
    FRED + Yahoo Finance · Export PNG for newsletter
</div>
""", unsafe_allow_html=True)
