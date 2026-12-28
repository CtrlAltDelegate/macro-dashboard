import numpy as np
import pandas as pd
import pytest

import config
from data import store
from data.fred_data import fetch_vintages
from data.point_in_time import PointInTime
from fakes import fake_vintages, macro_inputs
from models import analogs, macro_state
from models.analogs import ANALOGS, FREQUENCY, HORIZONS, STEADY, backtest, beats_baselines, find_analogs, later_outcomes, score_table
from models.macro_state import FEATURES, STATES, change, classify, monthly, monthly_claims, sahm, state_history, z_long
from test_app import metrics, offline_markets, run_app  # noqa: F401 (fixture)

END = pd.Timestamp("2026-11-30")
D = pd.Timestamp


@pytest.fixture(scope="module")
def history():
    return state_history(PointInTime(macro_inputs(END), {}), END)


# ---------- what was known when

@pytest.fixture
def vintages(tmp_path):
    conn = store.connect(tmp_path)
    store.replace_vintages(conn, "UNRATE", fake_vintages("UNRATE"))
    yield store.read_vintages(conn, "UNRATE")
    conn.close()


def test_as_of_returns_what_was_published_that_day(vintages):
    today = pd.Series([1.0, 2.5, 3.0], index=pd.date_range("2026-01-01", periods=3, freq="MS"))
    source = PointInTime({"UNRATE": today}, {"UNRATE": vintages})
    assert list(source.as_of("UNRATE", D("2026-04-09"))) == [1.0, 2.0]     # before the revision
    assert list(source.as_of("UNRATE", D("2026-04-10"))) == [1.0, 2.5, 3.0]
    assert not source.is_approximate("UNRATE", D("2026-02-10")) and source.is_approximate("UNRATE", D("2026-02-09"))
    # Before the first vintage: today's value, once a normal release delay has passed
    assert list(source.as_of("UNRATE", D("2026-02-09"))) == [] and source.first_vintage["UNRATE"] == D("2026-02-10")


def test_release_delays_without_vintages():
    month = pd.Series([1.0], index=[D("2026-10-01")])
    source = PointInTime({"CPILFESL": month, "GS10": month, "GDPC1": month, "DGS10": pd.Series([4.0], index=[D("2026-10-30")])}, {})
    for sid, first_day in [("CPILFESL", "2026-11-20"), ("GDPC1", "2027-02-04"), ("DGS10", "2026-11-02"),
                           ("GS10", "2026-11-02")]:  # dated October 1, but an average of all of October
        assert source.as_of(sid, D(first_day) - pd.Timedelta(days=1)).empty and len(source.as_of(sid, D(first_day))) == 1, sid
    assert source.is_approximate("CPILFESL", END) and not source.is_approximate("GS10", END)
    assert source.as_of("BAA", END).empty


@pytest.mark.parametrize("sid", config.REWRITTEN_SERIES)
def test_series_with_rewritten_history_are_refused(sid):
    with pytest.raises(ValueError, match="rewrites its history"):
        PointInTime({}, {}).as_of(sid, END)


def test_short_vintage_download_is_an_error(monkeypatch):
    import data.fred_data as fred_data

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"count": 5, "observations": [{"date": "2026-01-01", "value": ".", "realtime_start": "a", "realtime_end": "b"}] * self.rows}

    monkeypatch.setattr(fred_data.requests, "get", lambda *a, **k: Reply())
    Reply.rows = 4
    with pytest.raises(ValueError, match="4 of 5"):
        fetch_vintages("UNRATE")
    Reply.rows = 5
    assert fetch_vintages("UNRATE")["value"].isna().all()


# ---------- macro state

def test_missing_month_stays_missing():
    s = pd.Series(np.arange(24.0), index=pd.date_range("2024-12-01", periods=24, freq="MS")).drop(D("2025-10-01"))
    a = monthly(s.index.to_numpy(), s.to_numpy(), D("2026-12-28"))
    assert np.isnan(a[-15]) and np.isnan(change(a, 12)[-3])      # October 2025, and October 2026's change from it
    assert change(a, 12)[-2] == 12 and np.isnan(a[-1])


def test_claims_wait_for_the_whole_month():
    weeks = pd.date_range("2026-10-03", "2026-11-21", freq="W-SAT").to_numpy()
    values = np.arange(float(len(weeks)))
    a = monthly_claims(weeks, values, D("2026-11-27"))
    assert a[-2] == 2.0 and np.isnan(a[-1])                      # November 28 is still to come
    full = pd.date_range("2026-10-03", "2026-11-28", freq="W-SAT").to_numpy()
    assert monthly_claims(full, np.arange(9.0), END)[-1] == 6.5


def test_z_long_needs_history_is_limited_and_drops_old_readings():
    flat = np.r_[np.tile([1.0, -1.0], 60), 50.0]
    assert z_long(flat) == 3 and z_long(-flat) == -3
    assert np.isnan(z_long(flat[-119:])) and np.isnan(z_long(np.r_[flat, [np.nan] * 4]))
    assert z_long(np.r_[flat, [np.nan] * 3]) == 3


def test_sahm_rule():
    assert sahm(np.r_[np.full(12, 4.0), 4.2, 4.5, 4.8]) == pytest.approx(0.5)
    assert sahm(np.r_[np.full(12, 4.0), 4.2, np.nan, 4.8]) == pytest.approx(0.5)
    assert np.isnan(sahm(np.full(10, 4.0)))


@pytest.mark.parametrize("growth, inflation, state", [
    (0.0, -0.1, "Expansion"), (0.0, 0.0, "Overheating"), (-0.1, -0.1, "Slowdown"), (-0.1, 0.0, "Stagflation"), (np.nan, 1, None)])
def test_classify(growth, inflation, state):
    assert classify(growth, inflation) == state


def test_history_covers_every_state_and_marks_approximate_rows(history):
    assert history.index[0].year == 1978 and history.index[-1] == END and len(history) > 580
    assert set(history["state"]) == set(STATES) and history["approximate"].all()
    assert (history["borderline"] == ((history["growth"].abs() < 0.25) | (history["inflation"].abs() < 0.25))).all()
    assert (history["stress"] == ((history["credit"] >= 1.5) | (history["sahm"] >= 0.5))).all()


def test_missing_input_means_no_state():
    inputs = macro_inputs(END)
    inputs["CPILFESL"] = inputs["CPILFESL"].iloc[:-6]
    last = state_history(PointInTime(inputs, {}), END).iloc[-1]
    assert pd.isna(last["state"]) and np.isnan(last["inflation"]) and not np.isnan(last["growth"])


# ---------- nothing later can change a past result

def test_future_data_cannot_change_a_past_result():
    cut = D("2015-06-30")
    inputs, tampered = macro_inputs(END), macro_inputs(END)
    for sid, s in tampered.items():
        s[s.index > cut] = s[s.index > cut] * 3 + 7
    # Vintages published after the cut, including revisions to values from before it
    vintage = pd.DataFrame({"obs_date": inputs["UNRATE"].index, "value": inputs["UNRATE"].to_numpy(),
                            "realtime_start": np.maximum(inputs["UNRATE"].index + pd.Timedelta(days=40), D("1960-01-01")),
                            "realtime_end": D("2262-01-01")})
    revised = vintage.copy()
    old = revised["realtime_start"] <= cut
    revised.loc[old, "realtime_end"] = cut + pd.Timedelta(days=30)
    revised.loc[~old, "value"] += 5
    rewrite = vintage[old].assign(value=99.0, realtime_start=cut + pd.Timedelta(days=31))
    a = state_history(PointInTime(inputs, {"UNRATE": vintage}), END)
    b = state_history(PointInTime(tampered, {"UNRATE": pd.concat([revised, rewrite])}), END)
    pd.testing.assert_frame_equal(a.loc[:cut], b.loc[:cut])
    assert not a.loc[cut:].iloc[1:][list(FEATURES)].equals(b.loc[cut:].iloc[1:][list(FEATURES)])

    x, y = find_analogs(a.loc[:cut]), find_analogs(b.loc[:cut])
    pd.testing.assert_frame_equal(x.odds, y.odds)
    pd.testing.assert_frame_equal(x.picks, y.picks)
    assert (x.limit, x.nearest) == (y.limit, y.nearest)
    # A forecast can only be scored once its outcome is in, so compare those already scored at the cut
    done = a.index[a.index <= cut][-13]
    s, t = (z[z["month"] <= done].reset_index(drop=True) for z in (backtest(a), backtest(b)))
    pd.testing.assert_frame_equal(s, t)
    assert len(s) > 1000


# ---------- analogs

def test_picks_follow_the_rules(history):
    found = find_analogs(history)
    at = np.sort(history.index.get_indexer(found.picks.index))
    assert len(at) == 20 and np.diff(at).min() >= 6 and at.max() <= len(history) - 1 - 12
    assert found.picks["weight"].sum() == pytest.approx(1)
    raw = 1 / (1 + found.picks["distance"])
    assert found.picks["weight"].values == pytest.approx((raw / raw.sum()).values)
    assert found.effective_sample == pytest.approx(1 / (found.picks["weight"] ** 2).sum()) and found.effective_sample <= 20
    assert list(found.odds.index) == list(HORIZONS) and found.odds.sum(axis=1).values == pytest.approx(1)
    assert not find_analogs(history.iloc[:60])


def test_no_close_precedent(history):
    assert not find_analogs(history).no_precedent
    odd = history.copy()
    odd.iloc[-1, odd.columns.get_loc("oil_yoy")] = 2000.0
    assert find_analogs(odd).no_precedent


def test_later_outcomes(history):
    picks = history.index[[100, 200]]
    stocks = pd.Series(np.linspace(100, 7000, 20000), index=pd.date_range(end=END, periods=20000))
    out = later_outcomes(history, picks, stocks)
    assert out["unemployment", 12].iloc[0] == pytest.approx(history["unemployment"].iloc[112] - history["unemployment"].iloc[100])
    assert out["oil", 3].iloc[1] == pytest.approx(100 * (history["oil"].iloc[203] / history["oil"].iloc[200] - 1))
    assert out["stocks", 6].iloc[0] == pytest.approx(100 * (stocks[history.index[106]] / stocks[history.index[100]] - 1))
    assert "stocks" not in later_outcomes(history, picks, None).columns.get_level_values(0)


def test_backtest_scores(history):
    scores = backtest(history)
    table = score_table(scores).set_index(["horizon", "method"])
    assert set(scores["method"]) == set(analogs.METHODS) and (table["months"] > 300).all()
    steady = scores[scores["method"] == STEADY]
    assert set(steady["brier"]) <= {0.0, 2.0}  # certain, so exactly right or exactly wrong
    states = history["state"]
    right = (states == states.shift(-3)).loc[steady[steady["horizon"] == 3]["month"]]
    assert table.loc[(3, STEADY), "brier"] == pytest.approx(2 * (1 - right.mean()))
    assert score_table(backtest(history.iloc[:50])).empty and beats_baselines(score_table(backtest(history.iloc[:50]))) == {}


def test_beating_the_baselines_means_both_on_all_data():
    def table(rows):
        return pd.DataFrame([(a, h, m, b) for a, h, scores in rows for m, b in zip((ANALOGS, STEADY, FREQUENCY), scores)],
                            columns=["approximate", "horizon", "method", "brier"])
    rows = [(False, 3, (0.4, 0.5, 0.6)), (True, 3, (0.4, 0.5, 0.6)), (False, 6, (0.4, 0.5, 0.6)), (True, 6, (0.5, 0.45, 0.6)),
            (False, 12, (0.4, 0.5, 0.4)), (True, 12, (0.4, 0.5, 0.6))]
    assert beats_baselines(table(rows)) == {3: True, 6: False, 12: False}


# ---------- the tab

def test_scenarios_tab_shows_state_analogs_and_backtest(fake_fred, offline_markets, monkeypatch, tmp_path):  # noqa: F811
    today = pd.Timestamp.today().normalize()
    conn = store.connect(tmp_path)
    for sid, s in macro_inputs(today).items():
        store.add_observations(conn, sid, s, "fred")
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path))
    at = run_app()
    assert any("next run of python scripts/collect.py" in i.value for i in at.info)  # no vintages yet
    # One recent vintage, so older months are approximate
    s = macro_inputs(today)["UNRATE"]
    store.replace_vintages(conn, "UNRATE", pd.DataFrame({
        "obs_date": s.index.strftime("%Y-%m-%d"), "value": s.to_numpy(), "realtime_end": "9999-12-31",
        "realtime_start": np.maximum(s.index + pd.Timedelta(days=40), D("2015-01-01")).strftime("%Y-%m-%d")}))
    conn.close()
    import streamlit as st
    st.cache_data.clear()
    at = run_app()
    assert {"Macro State", "Fed Odds", "Historical Analogs"} <= {h.value for h in at.header}
    m = metrics(at)
    assert m["Macro state"] in STATES and m["Stress flag"] in ("On", "Off")
    table = next(d.value for d in at.dataframe if "brier" in d.value.columns)
    assert set(table["method"]) == set(analogs.METHODS) and set(table["Data"]) == {"Approximate"}
    assert any("equally weighted months" in c.value for c in at.caption)
