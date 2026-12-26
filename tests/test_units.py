import json

import numpy as np
import pandas as pd
import pytest

import config
import data.fred_data as fred_data
from charts.build import _score_credit_hy, build_credit_spreads_chart
from fakes import FRED_SERIES
from models import credit_stress, range_problem, screen
from test_app import metrics, offline_markets, run_app  # noqa: F401 (fixture)


def days(*values) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2026-12-01", periods=len(values)), dtype=float)


# ---------- unit check

def test_every_series_has_limits_that_its_test_data_fits():
    assert set(config.SERIES_LIMITS) == set(config.fred_series_ids())
    for sid, (unit, low, high) in config.SERIES_LIMITS.items():
        assert unit and low < high, sid
    for sid in set(FRED_SERIES) & set(config.SERIES_LIMITS):
        assert range_problem(sid, pd.Series(FRED_SERIES[sid][1](150), index=pd.date_range("2014-01-01", periods=150))) is None, sid


@pytest.mark.parametrize("sid, wrong", [
    ("FYGFGDQ188S", 32_446_075.7),   # the original bug: millions of dollars, not a percent
    ("WALCL", 6_749.7),              # billions, not millions
    ("ICSA", 181.0),                 # thousands, not claims
    ("BAMLH0A0HYM2", 355.0),         # basis points, not percent
])
def test_wrong_units_are_caught_anywhere_in_the_series(sid, wrong):
    _unit, low, high = config.SERIES_LIMITS[sid]
    fine = (low + high) / 2
    assert range_problem(sid, days(fine, np.nan, fine)) is None
    problem = range_problem(sid, days(fine, wrong, fine))
    assert sid in problem and "2026-12-02" in problem


def test_real_extremes_are_allowed():
    for sid, value in [("DCOILWTICO", -36.98), ("ICSA", 6_137_000), ("VIXCLS", 82.69), ("FYFSGDA188S", -26.9), ("DFF", 22.36)]:
        assert range_problem(sid, days(value)) is None, sid


def test_screen_blanks_only_the_bad_series_and_what_is_built_from_it():
    fiscal = pd.DataFrame({"DEFICIT_PCT_GDP": [5.8, 6.0], "DEBT_PCT_GDP": [97.0, 98.0], "INTEREST": [1.2e6, 1.3e6],
                           "GDP": [32_000.0, 33_000.0], "INTEREST_PCT_GDP": [3750.0, 3939.0]})
    fiscal.index = days(1, 2).index
    data = {"fiscal": fiscal, "btc": days(-5.0), "model_inputs": {"VIXCLS": days(15.0), "ICSA": days(181.0)}, "oil": None}
    out, problems = screen(data)
    assert out["fiscal"][["INTEREST", "INTEREST_PCT_GDP"]].isna().all().all()
    assert out["fiscal"][["DEFICIT_PCT_GDP", "DEBT_PCT_GDP", "GDP"]].notna().all().all()
    assert out["btc"].empty and out["model_inputs"]["ICSA"].empty and len(out["model_inputs"]["VIXCLS"]) == 1
    assert len(problems) == 3
    assert data["fiscal"]["INTEREST"].notna().all()  # the cached original is untouched


def test_bad_series_is_warned_about_and_never_reaches_the_ai(fake_fred, offline_markets, monkeypatch):  # noqa: F811
    import ai_summary
    seen = []
    monkeypatch.setattr(config, "CLAUDE_API_KEY", "fake")
    monkeypatch.setattr(ai_summary, "generate_ai_summary", lambda payload, *a, **k: seen.append(payload))
    monkeypatch.setitem(FRED_SERIES, "FYGFGDQ188S", ("QS", lambda n: np.linspace(1.1e7, 3.2e7, n)))
    monkeypatch.setitem(FRED_SERIES, "VIXCLS", ("B", lambda n: np.full(n, 1700.0)))
    at = run_app()
    warning = next(w.value for w in at.warning if "expected range" in w.value)
    assert "FYGFGDQ188S" in warning and "VIXCLS" in warning
    assert not {"Debt-to-GDP", "VIX"} & set(metrics(at))
    payload = seen[-1]
    assert "debt_to_gdp" not in payload and "VIX" not in payload["readings"]
    assert "interest_burden_pct" in payload and "HY OAS" in payload["readings"]  # the rest still gets through
    assert "1700" not in json.dumps(payload)


def test_good_data_raises_no_warning(fake_fred, offline_markets):  # noqa: F811
    at = run_app()
    assert not [w.value for w in at.warning if "expected range" in w.value]
    m = metrics(at)
    assert m["Debt-to-GDP"] == "98.0%" and "Interest Payments ($B)" in m


# ---------- one set of high-yield levels

@pytest.mark.parametrize("oas, level, stance", [
    (3.99, "Low", "bullish"), (4.0, "Moderate", "neutral"), (5.99, "Moderate", "neutral"), (6.0, "High", "bearish")])
def test_high_yield_levels_match_everywhere(monkeypatch, oas, level, stance):
    from api import regime_engine
    assert credit_stress(oas) == level
    monkeypatch.setattr(regime_engine, "fetch_yield_curve_data", lambda **k: pd.DataFrame())
    monkeypatch.setattr(regime_engine, "fetch_liquidity_data", lambda **k: pd.DataFrame())
    monkeypatch.setattr(regime_engine, "fetch_macro_risk_data", lambda **k: pd.DataFrame({"CREDIT_STRESS": days(oas)}))
    (signal,), = [regime_engine._derive_auto_signals()]
    assert signal["stance"] == stance and "<4%" in signal["notes"] and ">=6%" in signal["notes"]


def test_chart_lines_and_radar_use_the_shared_settings():
    fig = build_credit_spreads_chart(pd.DataFrame({"CREDIT_STRESS": days(3.5, 3.6)}))
    assert [s.y0 for s in fig.layout.shapes] == [config.HY_OAS_MODERATE, config.HY_OAS_HIGH]
    # The radar's curve is unchanged: 15 + 3.33x to 3%, 25 + 13.75(x-3) to 7%, then 80 + 7.5(x-7)
    for oas, score in [(0, 15), (1.5, 20), (3, 25), (5, 52.5), (7, 80), (8, 87.5), (12, 100)]:
        assert _score_credit_hy(oas) == pytest.approx(score, abs=0.01)
    assert _score_credit_hy(None) == 50
