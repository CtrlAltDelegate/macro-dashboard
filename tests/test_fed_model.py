"""Fed model, gap finder, forecast log, scorecard and the AI explanation's number check."""
import json
import sqlite3
import types

import numpy as np
import pandas as pd
import pytest

import ai_summary
import config
from data import fed_inputs, fomc, kalshi, store
from data.point_in_time import PointInTime
from fakes import fed_futures, kalshi_markets, macro_inputs
from models import fed_model, gaps, scenario_facts, scorecard
from models.fed_model import BENCHMARK, FEATURES, MODEL
from models.fed_odds import OUTCOMES
from models.number_check import unsupported_numbers
from models.units import is_stale
from scripts import collect
from test_app import offline_markets, run_app  # noqa: F401
from test_signals_and_ai import fake_claude  # noqa: F401

END = pd.Timestamp("2026-12-28")
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
DECISIONS = fomc.decision_table(EMPTY, EMPTY)
JAN = pd.Timestamp("2027-01-27")


def inputs(end=END) -> dict[str, pd.Series]:
    raw = macro_inputs(end)
    days = pd.bdate_range("1993-01-01", end)
    quarters = pd.date_range("1960-01-01", "2036-10-01", freq="QS")
    n = np.arange(len(days))
    return {"PCEPILFE": raw["CPILFESL"], "UNRATE": raw["UNRATE"], "NROU": pd.Series(5.0, index=quarters),
            "FEDTARMDLR": pd.Series([4.3, 3.4], index=pd.to_datetime(["2012-01-25", "2026-12-09"])),
            "DGS2": pd.Series(3 + 2 * np.sin(n / 700), index=days), config.STOCKS: pd.Series(500 * np.exp(n / 3000) * (1 + 0.1 * np.sin(n / 90)), index=days)}


@pytest.fixture(scope="module")
def source():
    return PointInTime(inputs(), {})


@pytest.fixture(scope="module")
def sample(source):
    return fed_model.build_sample(source, DECISIONS, 7)


# ---------- the plan's worked examples

def test_taylor_rule_example():
    assert fed_model.taylor_rate(1.4, 3.0, 4.2, 4.2) == pytest.approx(4.90)
    assert fed_model.taylor_rate(1.4, 3.0, 4.2, 4.2) - 4.125 == pytest.approx(0.775)


@pytest.mark.parametrize("model, blend, edge, flag", [(0.60, 0.4125, 0.026, False), (0.75, 0.4500, 0.064, True)])
def test_gap_examples(model, blend, edge, flag):
    e = gaps.edges(model, 0.33, 0.37)
    assert gaps.fee(0.37) == pytest.approx(0.0163, abs=5e-5)
    assert e["blend"] == pytest.approx(blend) and e["yes"] == pytest.approx(edge, abs=5e-4)
    row = gaps.gap_table({o: model for o in OUTCOMES}, {"hold": (0.33, 0.37)}, True).iloc[0]
    assert (row["side"], bool(row["flag"])) == ("yes", flag)


def test_score_examples():
    model, market = scorecard.brier([0.02, 0.38, 0.60], 1), scorecard.brier([0.01, 0.64, 0.35], 1)
    assert model == pytest.approx(0.745, abs=5e-4) and market == pytest.approx(0.252, abs=5e-4)
    assert scorecard.skill(model, market) == pytest.approx(-1.95, abs=0.01)
    assert scorecard.log_loss([0.0, 1.0], 0) == pytest.approx(-np.log(0.01))


# ---------- decisions

def test_decisions_are_filled_from_the_target_range():
    days = pd.date_range("2026-12-01", "2027-03-01")
    upper = pd.Series(np.select([days <= "2026-12-09", days <= "2027-01-27", days <= "2027-02-10"], [4.0, 4.25, 4.5], 3.5), index=days)
    table = fomc.decision_table(upper - 0.25, upper)
    jan, surprise = table.iloc[-2], table.iloc[-1]
    assert jan["decision_date"] == JAN and jan["scheduled"] and (jan["target_upper_before"], jan["target_upper_after"]) == (4.25, 4.5)
    assert surprise["decision_date"] == pd.Timestamp("2027-02-10") and not surprise["scheduled"] and surprise["target_lower_after"] == 3.25
    # The day of the decision still shows the old target, so nothing is settled yet
    assert fomc.decision_table((upper - 0.25)[:JAN], upper[:JAN])["decision_date"].max() == pd.Timestamp("2026-12-09")


def test_outcomes_of_real_decisions():
    named = {f"{d.decision_date:%Y-%m-%d}": OUTCOMES[fed_model.outcome_index(d.target_upper_before, d.target_upper_after)] for d in DECISIONS.itertuples()}
    assert named["2008-12-16"] == "cut 50+" and named["2022-06-15"] == "hike 50+" and named["2026-12-09"] == "hike 25" and named["2026-10-28"] == "hold"


# ---------- the model

def test_sample_leaves_out_emergency_moves_but_remembers_them(sample):
    assert len(sample) == int(DECISIONS["scheduled"].sum()) and pd.Timestamp("2020-03-15") not in sample.index
    assert sample.loc["2020-04-29", "last_decision"] == -1 and sample.loc["2020-04-29", "lower"] == 0
    assert sample[list(FEATURES)].notna().all().all()


def test_market_pricing_is_only_in_the_benchmark():
    assert "two_year_gap" not in FEATURES and set(fed_model.BENCHMARK_FEATURES) - set(FEATURES) == {"two_year_gap"}


def test_changing_the_future_does_not_change_a_past_forecast(source, sample):
    cut = pd.Timestamp("2010-06-30")
    changed = {sid: s.where(s.index <= cut, s * 3 + 1) if sid != "NROU" else s for sid, s in inputs().items()}
    decisions = DECISIONS.copy()
    late = decisions["decision_date"] > cut
    decisions.loc[late, "target_upper_after"] += 0.5
    other = fed_model.build_sample(PointInTime(changed, {}), decisions, 7)
    pd.testing.assert_frame_equal(sample[sample.index <= cut], other[other.index <= cut])
    a, b = (fed_model.backtest(s[s.index <= "2012-01-01"]) for s in (sample, other))
    a, b = (s[s["decision"] <= cut].reset_index(drop=True) for s in (a, b))
    assert len(a) > 100
    pd.testing.assert_frame_equal(a, b)


def test_features_stop_the_day_before_the_forecast(source):
    base = fed_model.features_as_of(source, DECISIONS, pd.Timestamp("2020-06-01"))
    raw = inputs()
    raw[config.STOCKS] = raw[config.STOCKS].where(raw[config.STOCKS].index < "2020-06-01", 1.0)
    assert fed_model.features_as_of(PointInTime(raw, {}), DECISIONS, pd.Timestamp("2020-06-01")) == base
    raw[config.STOCKS] = raw[config.STOCKS][:"2020-05-01"]  # a month without prices is missing, not carried forward
    assert np.isnan(fed_model.features_as_of(PointInTime(raw, {}), DECISIONS, pd.Timestamp("2020-06-01"))["stock_move"])


def test_regression_recovers_a_clear_pattern_and_the_penalty_calms_it():
    rng = np.random.default_rng(0)
    x = rng.normal(size=600)
    outcome = np.where(x + rng.logistic(size=600) / 4 > 0.7, 3, np.where(x + rng.logistic(size=600) / 4 < -0.7, 1, 2))
    data = pd.DataFrame({"x": x, "outcome": outcome})
    loose, tight = (fed_model.fit(data, ("x",), c) for c in (0.3, 300.0))
    odds = {v: fed_model.predict(loose, {"x": v, "lower": 1.0}) for v in (-2.0, 0.0, 2.0)}
    assert odds[-2.0][:2].sum() > 0.9 and odds[0.0][2] > 0.7 and odds[2.0][3:].sum() > 0.9
    assert fed_model.predict(tight, {"x": 2.0, "lower": 1.0})[3:].sum() < odds[2.0][3:].sum()
    # At the solution the average odds match how often each class happened (the intercept is nearly free)
    average = np.mean([fed_model.predict(loose, {"x": v, "lower": 1.0}) for v in x], axis=0)
    assert average[2] == pytest.approx((outcome == 2).mean(), abs=1e-3)


def test_size_shares_add_one_and_zero_bound_rules_out_cuts(sample):
    model = fed_model.fit(sample, FEATURES, 10.0)
    count = np.bincount(sample["outcome"], minlength=5)
    assert model.big_cut == pytest.approx((count[0] + 1) / (count[0] + count[1] + 2))
    row = sample.iloc[-1].to_dict()
    free, floor = fed_model.predict(model, {**row, "lower": 1.0}), fed_model.predict(model, {**row, "lower": 0.0})
    assert free.sum() == pytest.approx(1) == floor.sum() and free[:2].min() > 0 and floor[:2].sum() == 0
    assert floor[2] / floor[3] == pytest.approx(free[2] / free[3])


def test_penalty_ignores_the_test_period(sample):
    changed = sample.copy()
    changed.loc[changed.index >= config.FED_TEST_START, "outcome"] = 0
    assert fed_model.choose_penalty(sample, FEATURES) == fed_model.choose_penalty(changed, FEATURES)


def test_backtest_scores_every_method_on_the_same_meetings(sample):
    scores = fed_model.backtest(sample)
    assert scores["decision"].min() >= pd.Timestamp(config.FED_TEST_START)
    assert scores.groupby("decision")["method"].nunique().eq(len(fed_model.METHODS)).all()
    assert scores[list(OUTCOMES)].sum(axis=1).to_numpy() == pytest.approx(1)
    assert set(fed_model.backtest_table(scores)["method"]) == set(fed_model.METHODS) and isinstance(fed_model.beats_baselines(scores), bool)


def test_model_must_beat_every_rule_on_both_kinds_of_data():
    better = dict(zip(fed_model.METHODS, (0.3, 0.2, 0.5, 0.4, 0.6)))
    rows = [{"method": m, "brier": b, "approximate": a} for m, b in better.items() for a in (True, False)]
    assert fed_model.beats_baselines(pd.DataFrame(rows))
    rows[6]["brier"] = 0.1  # repeating the last decision wins on one kind
    assert not fed_model.beats_baselines(pd.DataFrame(rows))


def test_forecast_needs_every_input(source):
    made = fed_model.forecast(source, DECISIONS, JAN, END)
    assert set(made) == {MODEL, BENCHMARK} and all(sum(m["odds"].values()) == pytest.approx(1) for m in made.values())
    assert made == fed_model.forecast(source, DECISIONS, JAN, END)  # same inputs, same hash
    raw = inputs()
    raw["DGS2"] = raw["DGS2"][:"2026-11-01"]
    assert set(fed_model.forecast(PointInTime(raw, {}), DECISIONS, JAN, END)) == {MODEL}


# ---------- gaps

def test_nothing_is_flagged_when_sources_disagree_or_quotes_are_unusable():
    model = dict(zip(OUTCOMES, (0, 0, 0.0, 1.0, 0)))
    quotes = {"hold": (0.60, 0.62), "hike 25": (0.30, 0.55)}
    table = gaps.gap_table(model, quotes, True)
    assert list(table["outcome"]) == ["hold"] and table["side"][0] == "no" and table["flag"][0]
    assert not gaps.gap_table(model, quotes, False)["flag"].any()


# ---------- scorecard

def log_rows(meetings, model=0.9, market=0.6, horizon=7):
    rest = lambda p: {o: p if o == "hold" else (1 - p) / 4 for o in OUTCOMES}
    return pd.DataFrame([{"event_key": f"E{i}", "horizon": str(horizon), "model_name": name, "probs_json": json.dumps(rest(p)), "status": "ok"}
                         for i in range(meetings) for name, p in ((MODEL, model), ("Kalshi", market))])


def test_scorecard_works_with_nothing_scored():
    empty = scorecard.score_forecasts(pd.DataFrame(columns=["event_key", "horizon", "model_name", "probs_json", "status"]), {})
    assert empty.empty and scorecard.live_table(empty).empty and scorecard.gate(empty).meetings == 0 and not scorecard.gate(empty).passed


@pytest.mark.parametrize("meetings, model, horizon, passed", [(24, 0.9, 7, True), (23, 0.9, 7, False), (30, 0.3, 7, False), (30, 0.9, 1, False)])
def test_gate_needs_24_meetings_a_clear_win_and_the_7_day_mark(meetings, model, horizon, passed):
    scored = scorecard.score_forecasts(log_rows(meetings, model, horizon=horizon), {f"E{i}": "hold" for i in range(meetings)})
    assert scorecard.gate(scored).passed is passed


def test_missed_and_unresolved_forecasts_are_not_scored():
    rows = log_rows(3)
    rows.loc[0, ["probs_json", "status"]] = None, "missed"
    scored = scorecard.score_forecasts(rows, {"E0": "hold", "E1": "hike 25"})
    assert len(scored) == 3 and scorecard.gate(scored).meetings == 1  # E0 has no model forecast, E2 no outcome


def test_calibration_pools_outcomes():
    table = scorecard.calibration(np.array([[0, 0, 1.0, 0, 0], [0, 0, 0.5, 0.5, 0]]), np.array([2, 3]))
    assert table["count"].sum() == 10 and table.iloc[-1].to_dict() == {"range": "80 to 100%", "said": 100, "happened": 100, "count": 1}


# ---------- the log

def fill(folder, end):
    """An archive with everything the forecasts need except Kalshi's quotes."""
    conn = store.connect(folder)
    for sid, s in inputs(end).items():
        store.add_observations(conn, sid, s, "yahoo" if sid == config.STOCKS else "fred")
        if sid in ("PCEPILFE", "UNRATE", "NROU"):
            published = pd.Series(pd.Timestamp("2026-12-01"), index=s.index)
            if sid != "NROU":  # a month's figure comes out after the month ends; NROU is projected years ahead
                published = published.clip(lower=pd.Series(s.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1), index=s.index))
            store.replace_vintages(conn, sid, pd.DataFrame({"obs_date": s.index.strftime("%Y-%m-%d"), "value": s.values,
                                                            "realtime_start": published.dt.strftime("%Y-%m-%d").values, "realtime_end": "9999-12-31"}))
    for ticker, s in fed_futures(end).items():
        store.add_observations(conn, ticker, s, "yahoo")
    days = pd.date_range(end - pd.Timedelta(days=88), end)
    store.add_observations(conn, "DFF", pd.Series(4.14, index=days), "fred")
    store.add_observations(conn, "DFEDTARL", pd.Series(4.0, index=days), "fred")
    store.add_observations(conn, "DFEDTARU", pd.Series(4.25, index=days), "fred")
    return conn


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "_code_version", lambda: "abc123")
    conn = fill(tmp_path, END)
    yield conn
    conn.close()


def run_log(conn, when, quotes=True):
    now = pd.Timestamp(when, tz="America/New_York").tz_convert("UTC")
    if quotes:
        store.add_quotes(conn, "kalshi", [kalshi.to_quote(m) for m in kalshi_markets("KXFEDDECISION")], (now - pd.Timedelta(minutes=5)).isoformat())
    if store.first_run(conn, "forecasts") is None:
        conn.execute("INSERT INTO job_runs (job, started_at, status) VALUES ('forecasts', ?, 'ok')", (now.isoformat(),))
    return collect.log_forecasts(conn, now)


def test_forecasts_are_saved_once_on_the_day(archive):
    assert run_log(archive, "2026-12-28 21:00") == (4, [])
    assert run_log(archive, "2026-12-28 23:00") == (0, [])
    rows = store.read_forecasts(archive)
    assert set(rows["model_name"]) == {MODEL, BENCHMARK, "Futures", "Kalshi"} and set(rows["event_key"]) == {"FOMC-2027-01-27"} and set(rows["horizon"]) == {"30"}
    assert (rows["model_version"] == "abc123").all() and rows["input_hash"].str.fullmatch("[0-9a-f]{16}").all()
    assert all(sum(json.loads(p).values()) == pytest.approx(1) for p in rows["probs_json"])


def test_a_missed_day_is_recorded_and_never_filled_in(archive):
    assert run_log(archive, "2026-12-27 21:00") == (0, [])     # nothing due; December's meeting was before the log began
    assert run_log(archive, "2026-12-29 21:00") == (4, [])
    rows = store.read_forecasts(archive)
    assert set(rows["status"]) == {"missed"} and rows["probs_json"].isna().all()
    assert run_log(archive, "2026-12-29 22:00") == (0, [])


def test_a_source_down_all_day_is_missed_but_can_recover_the_same_day(archive):
    added, problems = run_log(archive, "2026-12-28 09:00", quotes=False)
    assert added == 3 and "Kalshi" in problems[0]
    assert run_log(archive, "2026-12-28 21:00") == (1, [])
    assert set(store.read_forecasts(archive)["status"]) == {"ok"}


def test_outcomes_wait_for_the_day_after(archive):
    run_log(archive, "2026-12-28 21:00")
    store.add_observations(archive, "DFEDTARU", pd.Series(4.25, index=pd.date_range("2026-12-29", JAN)), "fred")
    store.add_observations(archive, "DFEDTARL", pd.Series(4.0, index=pd.date_range("2026-12-29", JAN)), "fred")
    assert collect.record_outcomes(archive) == (0, [])
    after = pd.DatetimeIndex([JAN + pd.Timedelta(days=1)])
    store.add_observations(archive, "DFEDTARU", pd.Series(4.5, index=after), "fred")
    store.add_observations(archive, "DFEDTARL", pd.Series(4.25, index=after), "fred")
    assert collect.record_outcomes(archive) == (1, []) and collect.record_outcomes(archive) == (0, [])
    assert store.read_outcomes(archive) == {"FOMC-2027-01-27": "hike 25"}
    scored = scorecard.score_forecasts(store.read_forecasts(archive), store.read_outcomes(archive))
    assert len(scored) == 4 and scorecard.live_table(scored)["skill"].notna().sum() == 3


def test_saved_forecasts_and_outcomes_cannot_be_edited(archive, tmp_path):
    run_log(archive, "2026-12-28 21:00")
    store.save_outcome(archive, "FOMC-2027-01-27", "hold", "test")
    for sql in ("UPDATE forecasts SET probs_json = '{}'", "DELETE FROM forecasts", "UPDATE outcomes SET outcome = 'hold'", "DELETE FROM outcomes",
                "INSERT INTO forecasts (created_at, event_key, horizon, model_name, status) VALUES ('t', 'FOMC-2027-01-27', '30', 'Model', 'ok')",
                "INSERT INTO outcomes VALUES ('FOMC-2027-01-27', 't', 'hold', 'x')"):
        with pytest.raises(sqlite3.IntegrityError):
            archive.execute(sql)
    reader = store.connect_read_only(tmp_path)  # what the dashboard uses
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.execute("INSERT INTO job_runs (job, started_at, status) VALUES ('x', 't', 'ok')")
    reader.close()


def test_version_1_archive_is_upgraded_with_its_data(tmp_path):
    old = sqlite3.connect(tmp_path / store.DB_NAME)
    old.executescript(store._SCHEMA + "PRAGMA user_version=1; INSERT INTO observations VALUES ('X', '2026-01-01', 1.0, 't', 'fred');")
    old.close()
    conn = store.connect(tmp_path)
    assert conn.execute("PRAGMA user_version").fetchone() == (2,) and conn.execute("SELECT COUNT(*) FROM observations").fetchone() == (1,)
    assert conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'").fetchone() == (6,)
    conn.close()


def test_stale_series():
    today = pd.Timestamp("2026-12-28")
    monthly = pd.date_range("2025-11-01", "2026-11-01", freq="MS")
    assert not is_stale(monthly, today) and is_stale(monthly[:-3], today) and is_stale(monthly[:0], today)
    assert is_stale(pd.bdate_range("2026-11-25", "2026-12-14"), today) and not is_stale(pd.bdate_range("2026-12-01", "2026-12-22"), today)


@pytest.mark.parametrize("today", ["2026-12-31", "2027-01-01", "2027-02-01"])
def test_model_runs_on_the_test_archive_after_the_year_turns(tmp_path, today):
    conn = fill(tmp_path, pd.Timestamp(today))
    source, decisions = fed_inputs.load_model_source(conn), fed_inputs.load_decisions(conn)
    conn.close()
    assert len(fed_model.build_sample(source, decisions, config.GATE_HORIZON))


def test_scenarios_tab_shows_the_model_gaps_and_scorecard(fake_fred, offline_markets, monkeypatch, tmp_path):  # noqa: F811
    today = pd.Timestamp.today().normalize()
    upcoming = fomc.scheduled_decisions()
    if not (upcoming > today + pd.Timedelta(days=1)).any() or today.year > 2027:
        pytest.skip("the fake quotes cover 2027 only")
    conn = fill(tmp_path, today)
    store.add_quotes(conn, "kalshi", [kalshi.to_quote(m) for m in kalshi_markets("KXFEDDECISION")])
    store.save_forecast(conn, "FOMC-2026-12-09", 7, MODEL, odds=dict(zip(OUTCOMES, (0, 0, 0.4, 0.6, 0))))
    store.save_forecast(conn, "FOMC-2026-12-09", 7, "Kalshi", odds=dict(zip(OUTCOMES, (0, 0, 0.2, 0.8, 0))))
    store.save_forecast(conn, "FOMC-2026-12-09", 1, MODEL, odds=None)
    store.save_outcome(conn, "FOMC-2026-12-09", "hike 25", "test")
    store.finish_job(conn, store.start_job(conn, "collect"), "ok")
    conn.close()
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path))
    at = run_app()
    headers = [h.value for h in at.header]
    assert headers.index("Fed Odds") < headers.index("Gaps") < headers.index("Stress Tests") < headers.index("Scorecard and Data Health")
    assert not any("Fed model or forecast log" in w.value for w in at.warning)  # (this archive has no data for the stress tests)
    tables = [d.value for d in at.dataframe]
    assert MODEL in set(next(t for t in tables if "Source" in t)["Source"])
    assert len(next(t for t in tables if "blend" in t)) == 5
    live = next(t for t in tables if "skill" in t)
    assert live.set_index("method").loc[MODEL, "skill"] == pytest.approx(1 - 0.32 / 0.08)
    assert {m.label: m.value for m in at.metric}["Meetings toward proof"] == "1 of 24"
    assert "What This Page Says" not in headers  # the AI is off
    next(c for c in at.sidebar.checkbox if "AI" in c.label).check().run()  # on, but with no key
    assert not at.exception and [h.value for h in at.header if h.value in ("What This Page Says", "Fed Odds")] == ["What This Page Says", "Fed Odds"]
    assert any(c.value.startswith("Written by rule") for c in at.caption)


# ---------- the AI's numbers

FACTS = {"odds": {"hike 25": 41, "hold": 45}, "date": "Jan 27, 2027", "basket": {"Credit event": -18}, "score": -0.62, "worth": 1234.5}


@pytest.mark.parametrize("text, bad", [
    ("Hold is 45% and a 25 bp hike 41%, by Jan 27, 2027.", []), ("The basket loses 18%, or -18%.", []), ("Growth is \u22120.6.", []),
    ("About 1,234.5 or 1,235.", []), ("Hold is 46%.", ["46"]), ("Hold is 45.3%.", ["45.3"]), ("It rises -45%.", ["-45"]),
    ("A one in four chance.", ["one in four"]), ("Roughly two-thirds likely.", ["two-thirds"]), ("Two sources agree.", [])])
def test_number_check(text, bad):
    assert unsupported_numbers(text, FACTS) == bad


def ask(fake, *texts):
    replies = iter(texts)

    def create(client, model, prompt, fields):
        fake.requests.append(prompt)
        return types.SimpleNamespace(stop_reason="end_turn", content=[types.SimpleNamespace(type="text", text=json.dumps({"scenario_read": next(replies)}))])
    return create


READ_FACTS = {"macro_state": {"state": "Slowdown", "borderline": True, "stress_flag": "off", "growth_score": -0.1, "inflation_score": -0.2},
              "reference_basket_percent_change": {"Credit event": -18, "Rally": 7}}


@pytest.mark.parametrize("replies, by_ai, calls", [
    (["The basket loses 18% while the S&P 500 falls."], True, 1), (["It loses 30%.", "It loses 18%."], True, 2), (["It loses 30%.", "It loses 31%."], False, 2)])
def test_a_wrong_number_gets_one_retry_then_rule_text(fake_claude, monkeypatch, replies, by_ai, calls):  # noqa: F811
    monkeypatch.setattr(ai_summary, "_create", ask(fake_claude, *replies))
    text, ai = ai_summary.generate_scenario_read(READ_FACTS, "2026-12-28")
    assert ai is by_ai and len(fake_claude.requests) == calls and not unsupported_numbers(text.replace("S&P 500", ""), READ_FACTS)
    if calls == 2:
        assert "30" in fake_claude.requests[1].split("An earlier answer")[1]
    assert ai_summary.generate_scenario_read(READ_FACTS, "2026-12-28") == (text, ai) and len(fake_claude.requests) == calls  # cached


def test_rule_text_covers_the_facts_without_new_numbers():
    model = {"decision": JAN, "odds": dict(zip(OUTCOMES, (0.01, 0.02, 0.45, 0.40, 0.12))), "beats_rules": False}
    table = gaps.gap_table(model["odds"], {"hold": (0.1, 0.11), "hike 25": (0.88, 0.89)}, True)
    facts = scenario_facts.build_facts(None, None, model, table, pd.Series({"Credit event": -17.6}))
    text = scenario_facts.fallback_text(facts)
    assert "Unproven" in text and "-18%" in text and not unsupported_numbers(text, facts)
    assert facts["gaps"]["flagged"] and scenario_facts.build_facts(None, None, None, None, None) == {}
