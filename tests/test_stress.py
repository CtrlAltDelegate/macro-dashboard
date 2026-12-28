"""Stress tests. Every holding here is made up."""
import logging
import math

import numpy as np
import pandas as pd
import pytest
import streamlit as st

import ai_summary
import config
import data
from data import store, stress_inputs
from data.stress_inputs import REFERENCE_BASKET, fresh_prices, load_holdings, load_scenarios, reference_basket
from models import stress
from models.stress import (COLUMNS, FACTORS, Position, analog_block_weights, black_scholes, fill_missing, fit_sensitivity, position_pnl,
                           position_value, price_move, run_scenarios, simulate, weekly_moves)
from test_app import offline_markets, run_app  # noqa: F401 (fixture)

D = pd.Timestamp
TODAY = D("2026-12-28")
ZERO = dict.fromkeys(COLUMNS, 0.0)
HEADER = "ticker,type,quantity,multiplier,right,strike,expiry,implied_vol\n"


def factor_levels(end=TODAY, years=8, seed=1) -> pd.DataFrame:
    days = pd.bdate_range(end - pd.DateOffset(years=years), end)
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 1, len(days))
    out = {}
    for i, (name, start, size, link) in enumerate([
            ("sp500", 3000, 0.010, 1), ("us2y", 3, 0.05, 0.3), ("us10y", 3.5, 0.05, 0.3), ("baa_spread", 2, 0.02, -0.5),
            ("wti", 60, 0.02, 0.4), ("dollar", 110, 0.003, -0.3), ("bitcoin", 9000, 0.03, 0.4), ("vix", 18, 0.05, -0.7)]):
        shock = size * (link * market + math.sqrt(1 - link ** 2) * rng.normal(0, 1, len(days)))
        out[name] = start * np.exp(np.cumsum(shock - size ** 2 / 2)) if FACTORS.get(name, True) else start + 1.5 * np.sin(np.arange(len(days)) / 300) + shock
    return pd.DataFrame(out, index=days)[list(COLUMNS)]


@pytest.fixture(scope="module")
def market():
    levels = factor_levels()
    weekly = weekly_moves(levels)
    stock = levels["sp500"] ** 1.5 / 1000
    closes = {"SPY": levels["sp500"] / 10, "ZZTOP": stock, "BTC-USD": levels["bitcoin"], "ZZNEW": stock.iloc[-100:]}
    return levels, weekly, closes, {t: fit_sensitivity(t, s, weekly) for t, s in closes.items()}


def option(right="call", quantity=1.0, strike=100.0, days=90, ticker="ZZTOP", vol=0.3):
    return Position(f"{ticker} {right}", ticker, "option", quantity, 100, right, strike, TODAY + pd.Timedelta(days=days), vol)


def run(positions, market, scenarios, replays=None):
    levels, weekly, closes, fits = market
    return run_scenarios(positions, closes, fits, levels, weekly, scenarios, replays or {}, 0.04, TODAY)


# ---------- the spec's "done when"

def test_zero_shock_gives_zero(market):
    price = float(market[2]["ZZTOP"].iloc[-1])
    held = [Position("a", "ZZTOP", "stock", 10), Position("b", "BTC-USD", "crypto", -0.5), Position("c", "CASH", "cash", 500),
            option(strike=price), option("put", -2, price)]
    result = run([Position(**{**p.__dict__, "label": str(i)}) for i, p in enumerate(held)], market, {"none": ZERO})
    assert result.pnl["none"].abs().max() < 1e-9 and result.totals["none"] == pytest.approx(0)


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("days", [1, 30, 700])
def test_long_option_never_loses_more_than_its_value(right, days):
    p = option(right, days=days)
    worth = position_value(p, 100.0, 0.04, TODAY)
    for move in (-150, -100, -50, -5, 0, 5, 50, 300):
        for vix in (-100, 0, 400):
            assert position_pnl(p, 100.0, move, vix, 0.04, TODAY) >= -worth - 1e-9


def test_totals_equal_the_sum_of_positions(market):
    held = [Position("a", "ZZTOP", "stock", 10), Position("b", "SPY", "etf", 3), Position("c", "CASH", "cash", 500), option()]
    result = run(held, market, *load_scenarios())
    for name in result.pnl:
        assert result.totals[name] == pytest.approx(sum(result.pnl.loc[p.label, name] for p in held))
    assert result.pnl.shape == (4, 9) and (result.pnl.loc["c"] == 0).all()


# ---------- pricing

def test_black_scholes_known_values():
    call, put = (float(black_scholes(100, 100, 1, 0.2, 0.05, r)) for r in ("call", "put"))
    assert call == pytest.approx(10.4506, abs=1e-4) and put == pytest.approx(5.5735, abs=1e-4)
    assert call - put == pytest.approx(100 - 100 * math.exp(-0.05))
    assert black_scholes([90, 120], 100, 0, 0.2, 0.05, "call") == pytest.approx([0, 20])


def test_long_dated_volatility_moves_less():
    assert stress.shocked_vol(0.2, 100, 30 / 365) == pytest.approx(0.4)
    assert stress.shocked_vol(0.2, 100, 120 / 365) == pytest.approx(0.3)


# ---------- sensitivities and scenarios

def test_sensitivities(market):
    levels, weekly, closes, fits = market
    assert fits["SPY"].direct and fits["SPY"].beta[0] == 1 and fits["SPY"].beta[1:].sum() == 0
    assert fits["ZZTOP"].beta[0] == pytest.approx(1.5, abs=0.08) and fits["ZZTOP"].r2 > 0.95 and not fits["ZZTOP"].weak
    assert fits["ZZTOP"].weeks == config.STRESS_WEEKS and fits["ZZNEW"] is None  # 20 weeks is too few
    noise = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(5).normal(0, 0.02, len(levels)))), index=levels.index)
    assert fit_sensitivity("ZZNOISE", noise, weekly).weak


def test_missing_factors_follow_the_covariance_formula(market):
    weekly = market[1]
    stated = {"sp500": -10.0, "us10y": 50.0}
    out, cov = fill_missing(stated, weekly), weekly.cov()
    known = list(stated)
    want = cov.loc[["wti"], known].to_numpy() @ np.linalg.inv(cov.loc[known, known].to_numpy()) @ [-10.0, 50.0]
    assert out["wti"] == pytest.approx(want[0]) and out["sp500"] == -10 and out["us10y"] == 50 and out.notna().all()
    assert (fill_missing({"sp500": 0.0}, weekly).abs() < 1e-12).all()


def test_weekly_moves_leave_out_negative_oil_and_unfinished_weeks():
    levels = factor_levels(end=D("2026-12-23"), years=2)
    before = weekly_moves(levels)
    assert before.index[-1] == D("2026-12-18")
    levels.loc["2026-06-15":"2026-06-19", "wti"] = -37.0
    after = weekly_moves(levels)
    assert set(before.index) - set(after.index) == {D("2026-06-19"), D("2026-06-26")} and np.isfinite(after.to_numpy()).all()


def test_replay_uses_actual_moves_where_they_exist(market):
    levels, weekly, closes, fits = market
    start, end = D("2024-03-01"), D("2024-06-03")
    late = {**closes, "LATE": closes["ZZTOP"]["2025-01-01":]}
    fits = {**fits, "LATE": fit_sensitivity("LATE", late["LATE"], weekly)}
    held = [Position("old", "ZZTOP", "stock", 1), Position("late", "LATE", "stock", 1), Position("new", "ZZNEW", "stock", 1)]
    result = run_scenarios(held, late, fits, levels, weekly, {}, {"r": (start, end)}, 0.04, TODAY)
    assert list(result.method["r"]) == ["actual", "estimated", ""] and np.isnan(result.pnl.loc["new", "r"])
    s = closes["ZZTOP"]
    assert result.pnl.loc["old", "r"] == pytest.approx(s.iloc[-1] * (s.asof(end) / s.asof(start) - 1))
    assert price_move(s, D("2000-01-01"), end) is None


def test_unpriced_position_is_missing_not_zero(market):
    result = run([Position("gone", "ZZGONE", "stock", 5), Position("a", "SPY", "etf", 1)], market, {"x": {"sp500": -10.0}})
    assert np.isnan(result.value["gone"]) and np.isnan(result.pnl.loc["gone", "x"])
    old = {"A": pd.Series([1.0], index=[TODAY - pd.Timedelta(days=8)]), "B": pd.Series([1.0], index=[TODAY - pd.Timedelta(days=7)])}
    assert list(fresh_prices(old, TODAY)) == ["B"]


# ---------- simulation

def test_simulation(market):
    levels, weekly, closes, fits = market
    held = [Position("a", "SPY", "etf", 100)]
    one, two = (simulate(held, closes, fits, weekly, 0.04, TODAY) for _ in range(2))
    assert (one.returns == two.returns).all() and len(one.returns) == 10_000 and one.blocks == len(weekly) - 3
    q = list(one.percentiles.values())
    assert q == sorted(q) and one.chance_of_big_loss == (one.returns < -10).mean()
    # Average result matches 13 average weeks
    assert one.returns.mean() == pytest.approx(100 * ((1 + weekly["sp500"].mean() / 100) ** 13 - 1), abs=0.6)
    half = simulate(held + [Position("c", "CASH", "cash", position_value(held[0], float(closes["SPY"].iloc[-1]), 0, TODAY))], closes, fits, weekly, 0.04, TODAY)
    assert half.returns == pytest.approx(one.returns / 2)
    assert simulate([Position("s", "SPY", "etf", -1)], closes, fits, weekly, 0.04, TODAY) is None


def test_simulated_long_options_lose_at_most_everything(market):
    levels, weekly, closes, fits = market
    price = float(closes["ZZTOP"].iloc[-1])
    for days in (20, 60, 400):
        out = simulate([option("put", strike=price, days=days)], closes, fits, weekly, 0.04, TODAY).returns
        assert out.min() >= -100 - 1e-9 and out.max() > 0


def test_simulation_blocks_come_only_from_similar_months(market):
    levels, weekly, closes, fits = market
    picks = pd.DataFrame({"weight": [0.5, 0.3, 0.2]}, index=pd.to_datetime(["2024-05-31", "2025-03-31", "1990-06-30"]))
    w = analog_block_weights(weekly, picks)
    months = weekly.index[:len(w)].to_period("M")
    assert w.sum() == pytest.approx(1) and w[months == "2024-05"].sum() == pytest.approx(0.625) and set(months[w > 0].astype(str)) == {"2024-05", "2025-03"}
    out = simulate([Position("a", "SPY", "etf", 1)], closes, fits, weekly, 0.04, TODAY, w)
    assert out.blocks == (w > 0).sum() and out.first >= D("2024-05-01") and out.last <= D("2025-04-30")
    assert simulate([Position("a", "SPY", "etf", 1)], closes, fits, weekly, 0.04, TODAY, np.zeros(len(w))) is None


# ---------- files

def test_holdings_file(tmp_path):
    assert load_holdings(tmp_path, TODAY) is None
    (tmp_path / "holdings.csv").write_text("\ufeff" + HEADER.replace("ticker", "Ticker") + """zztop,Stock,"1,200",,,,,
zztop,stock,5,,,,,
btc,crypto,0.5,,,,,
ZZTOP,option,-2,,P,95.5,2027-06-18,0.35
,cash,"$5,000",,,,,
,,,,,,,
""", encoding="utf-8")
    held, problems = load_holdings(tmp_path, TODAY)
    assert not problems and [p.label for p in held] == ["ZZTOP", "ZZTOP (2)", "BTC-USD", "ZZTOP 95.5 put Jun 18, 2027", "Cash"]
    assert [p.quantity for p in held] == [1200, 5, 0.5, -2, 5000] and held[3].multiplier == 100 and held[3].right == "put"


@pytest.mark.parametrize("row, message", [
    ("ZZSECRET,bond,5,,,,,", "type must be one of"), (",stock,5,,,,,", "ticker is missing"), ("ZZSECRET,stock,lots,,,,,", "quantity must be"),
    ("ZZSECRET,stock,nan,,,,,", "quantity must be"), ("ZZSECRET,option,1,,x,5,2027-06-18,0.3", "right must be"),
    ("ZZSECRET,option,1,,call,5,2027-06-18,30", "implied_vol must be a decimal"), ("ZZSECRET,option,1,,call,0,2027-06-18,.3", "strike must be"),
    ("ZZSECRET,option,1,,call,5,June,0.3", "expiry must look like"), ("ZZSECRET,option,1,,call,5,2026-12-28,0.3", "has expired")])
def test_bad_rows_are_reported_without_their_contents(tmp_path, row, message):
    (tmp_path / "holdings.csv").write_text(HEADER + row + "\nSPY,etf,1,,,,,\n", encoding="utf-8")
    held, (problem,) = load_holdings(tmp_path, TODAY)
    assert [p.ticker for p in held] == ["SPY"] and problem.startswith("Row 2: ") and message in problem and "ZZSECRET" not in problem


def test_scenarios_file(tmp_path):
    scenarios, replays = load_scenarios()
    assert len(scenarios) == 6 and scenarios["Growth scare"] == {"sp500": -15, "us2y": -75, "us10y": -50, "baa_spread": 100, "wti": -20}
    assert "wti" not in scenarios["Hawkish surprise"] and replays["2020 COVID crash"] == (D("2020-02-19"), D("2020-03-23"))
    path = tmp_path / "scenarios.yaml"
    for text, message in [("scenarios: {A: {gold: 5}}", "unknown factor gold"), ("scenarios: {A: {wti: auto}}", "at least one number"),
                          ("scenarios: {A: {wti: high}}", "must be a number"), ("a: [", "valid YAML"),
                          ("replays: {A: {start: 2022-01-03, end: 2021-01-01}}", "later end date")]:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_scenarios(path)


def test_reference_basket_is_equal_weight():
    closes = {t: pd.Series([10.0 * (i + 1)]) for i, t in enumerate(REFERENCE_BASKET)}
    assert [p.quantity * float(closes[p.ticker].iloc[-1]) for p in reference_basket(closes)] == pytest.approx([100_000 / 7] * 7)


# ---------- the tab, and where holdings must never go

@pytest.fixture
def archive(tmp_path, monkeypatch):
    levels = factor_levels(end=pd.Timestamp.today().normalize())
    conn = store.connect(tmp_path)
    for name, sid in {**stress_inputs._FACTOR_SERIES, "bills": "DGS3MO"}.items():
        store.add_observations(conn, sid, levels["us2y" if name == "bills" else name], "fred")
    conn.close()
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(data, "fetch_closes", lambda tickers, start=None, private=False: {t: levels["sp500"] / 7 for t in tickers if t != "ZZGONE"})
    monkeypatch.setattr(data, "fetch_index_history", lambda ticker, **k: levels["sp500"])
    return tmp_path


def text_of(at) -> str:
    return " ".join([str(t.value.to_csv()) for t in [*at.table, *at.dataframe]] + [str(e.value) for kind in (at.warning, at.info, at.caption, at.markdown) for e in kind])


def test_tab_uses_the_reference_basket_without_holdings(fake_fred, offline_markets, archive):  # noqa: F811
    at = run_app()
    headers = [h.value for h in at.header]
    assert headers.index("Fed Odds") < headers.index("Stress Tests")
    text = text_of(at)
    assert "reference basket" in text and "2008 crash" in text and "Growth scare" in text and "95th percentile" in text
    assert not any("could not be calculated" in w.value for w in at.warning)


def test_holdings_never_reach_the_ai_exports_or_logs(fake_fred, offline_markets, archive, monkeypatch, caplog):  # noqa: F811
    (archive / "holdings.csv").write_text(HEADER + "ZZPRIV,stock,98765,,,,,\nZZPRIV,option,3,,call,400,2030-01-18,0.3\nZZGONE,stock,4321,,,,,\n"
                                          "ZZPRIV,bond,4444,,,,,\n", encoding="utf-8")
    prompts, images, pdfs = [], [], []
    monkeypatch.setattr(config, "CLAUDE_API_KEY", "test-key", raising=False)
    monkeypatch.setattr(ai_summary, "claude_api_key", lambda: "test-key")
    monkeypatch.setattr(ai_summary, "ai_summary_available", lambda: True)
    monkeypatch.setattr(ai_summary, "generate_ai_summary", lambda *a, **k: prompts.append(repr((a, k))))
    monkeypatch.setattr(ai_summary, "generate_scenario_read", lambda *a, **k: (prompts.append("scenarios" + repr((a, k))) or "Read.", True))
    import plotly.io as pio

    import pdf_report
    real = pdf_report.build_dashboard_pdf
    monkeypatch.setattr(pdf_report, "build_dashboard_pdf", lambda *a, **k: pdfs.append(repr((a, k))) or real(*a, **{**k, "export_fn": lambda fig: None}))
    monkeypatch.setattr(pio, "to_image", lambda fig, *a, **k: images.append(str(fig)) or b"")
    caplog.set_level(logging.DEBUG)
    at = run_app()
    text = text_of(at)
    assert "ZZPRIV" in text and "Left out of every total" in text and "ZZGONE" in text and "Row 5: type must be" in text
    exports = {b.key for b in at.button if b.label == "Export PNG"}
    assert not any("stress" in str(k) for k in exports)
    next(c for c in at.sidebar.checkbox if "AI" in c.label).check().run()
    next(b for b in at.button if b.key == "prep_pdf").click().run()
    assert any(p.startswith("scenarios") and "reference_basket_percent_change" in p for p in prompts) and len(prompts) >= 2 and pdfs
    for private in ("ZZPRIV", "ZZGONE", "98765", "98,765", "4321"):
        for where in (prompts, images, pdfs, [r.getMessage() for r in caplog.records]):
            assert not any(private in item for item in where), private


def test_a_failure_does_not_log_the_holding(fake_fred, offline_markets, archive, monkeypatch, caplog):  # noqa: F811
    (archive / "holdings.csv").write_text(HEADER + "ZZPRIV,stock,98765,,,,,\n", encoding="utf-8")

    def boom(*a, **k):
        raise KeyError("ZZPRIV")

    monkeypatch.setattr(stress, "run_scenarios", boom)
    at = run_app()
    assert any("could not be calculated" in w.value for w in at.warning) and "ZZPRIV" not in caplog.text


def test_emailed_brief_never_reads_holdings():
    for name in ("send_brief.py", "brief_content.py", "ai_summary.py", "scripts/collect.py"):
        source = (config.PROJECT_ROOT / name).read_text(encoding="utf-8")
        assert not any(word in source.lower() for word in ("stress_inputs", "models.stress", "holdings")), name
