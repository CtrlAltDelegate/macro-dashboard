from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import data
import data.market_data as market_data
from data import kalshi, store
from data.fomc import load_fomc_calendar, scheduled_decisions
from fakes import fed_futures, kalshi_markets
from models.fed_odds import OUTCOMES, futures_odds, kalshi_odds, ladder_odds, midpoint, solve_rate_path, sources_disagree, split_move
from models.fed_view import FUTURES, KALSHI, LADDER, build_fed_view, odds_history, odds_table
from test_app import offline_markets, run_app  # noqa: F401 (fixture)

DECISIONS = scheduled_decisions()
D2027 = DECISIONS[DECISIONS.year == 2027]
TODAY = pd.Timestamp("2026-12-24")
NOW = pd.Timestamp("2026-12-24 23:00", tz="UTC")
DFF = pd.Series(4.14, index=pd.date_range("2026-12-10", "2026-12-22"))
UPPER = pd.Series(4.25, index=pd.date_range("2026-12-10", "2026-12-24"))


def month_averages(moves, start="2026-12-01", months=13, base=4.14, actual=DFF) -> pd.Series:
    """Each month's average rate, day by day, if the 2027 decisions made these moves."""
    days = pd.date_range(start, periods=months, freq="MS")
    days = pd.date_range(days[0], days[-1] + pd.offsets.MonthEnd(0))
    rate = pd.Series(base, index=days)
    for day, move in zip(D2027, moves):
        rate[rate.index > day] += move
    rate.update(actual)
    return rate.resample("MS").mean()


def quotes(markets=None) -> pd.DataFrame:
    markets = markets or [*kalshi_markets("KXFEDDECISION"), *kalshi_markets("KXFED")]
    return pd.DataFrame([kalshi.to_quote(m) for m in markets])


def closes(moves=(0.0,) * 8, days=40) -> pd.DataFrame:
    prices = 100 - month_averages(moves)
    return pd.DataFrame([prices] * days, index=pd.bdate_range(end=TODAY, periods=days))


# ---------- calendar

def test_calendar_covers_every_decision_since_1994():
    cal = load_fomc_calendar()
    assert list(cal.columns) == ["decision_date", "scheduled", "has_projections", "target_lower_before", "target_upper_before",
                                 "target_lower_after", "target_upper_after"]
    assert cal["decision_date"].is_monotonic_increasing and cal["decision_date"].is_unique
    per_year = cal[cal["scheduled"]].groupby(cal["decision_date"].dt.year).size()
    assert set(per_year.drop(2020)) == {8} and per_year[2020] == 7  # March 2020's meeting was replaced by two emergency ones
    done = cal.dropna(subset=["target_upper_after"])
    # Each decision starts where the last one ended, so no change is missing
    assert (done["target_upper_before"].iloc[1:].values == done["target_upper_after"].iloc[:-1].values).all()
    assert (done["target_lower_before"].iloc[1:].values == done["target_lower_after"].iloc[:-1].values).all()
    moved = cal[~cal["scheduled"]]
    assert len(moved) == 9 and (moved["target_upper_before"] != moved["target_upper_after"]).all()


def test_calendar_2027():
    cal = load_fomc_calendar().set_index("decision_date")
    year = cal[cal.index.year == 2027]
    assert [f"{d:%b} {d.day}{'*' if p else ''}" for d, p in year["has_projections"].items()] == [
        "Jan 27", "Mar 17*", "Apr 28", "Jun 9*", "Jul 28", "Sep 15*", "Oct 27", "Nov 17*"]
    assert tuple(cal.loc["2026-12-09", ["target_lower_after", "target_upper_after"]]) == (4.0, 4.25)


def test_calendar_is_not_running_out():
    assert (DECISIONS > pd.Timestamp.today()).sum() >= 2, "add the next year's dates to data/fomc_calendar.csv"


# ---------- futures

def test_2027_path_is_recovered_exactly():
    moves = [0.25, 0.25, 0.0, -0.25, 0.10, -0.50, 0.0, 0.05]
    path = solve_rate_path(month_averages(moves), DFF, DECISIONS)
    assert list(path.index) == list(D2027)
    assert (path["after"] - path["before"]).values == pytest.approx(moves, abs=1e-9)
    assert path["after"].values == pytest.approx(4.14 + np.cumsum(moves), abs=1e-9)


def test_price_errors_stay_small():
    noise = np.random.default_rng(0).choice([-0.005, 0.005], size=(200, 13))
    exact = month_averages([0.0] * 8)
    errors = np.array([(p := solve_rate_path(exact + n, DFF, DECISIONS))["after"] - p["before"] for n in noise])
    assert errors.std(axis=0).max() < 0.02  # half a basis point in, under two out (one month at a time: 3.9)


def test_partly_elapsed_month_and_unpublished_decision():
    # On January 28 the last published rate is January 26's, so the January 27 decision is still solved for
    actual = pd.Series(np.r_[np.full(20, 4.14), np.full(28, 4.10)], index=pd.date_range("2026-12-10", periods=48))
    assert actual.index[-1] == pd.Timestamp("2027-01-26")
    avg = month_averages([0.25] + [0.0] * 7, start="2027-01-01", base=4.10, actual=actual)
    path = solve_rate_path(avg, actual, DECISIONS)
    assert path.index[0] == pd.Timestamp("2027-01-27")
    assert path["after"].iloc[0] == pytest.approx(4.35) and path["before"].iloc[0] == pytest.approx(4.10)


def test_missing_contracts_drop_only_what_they_leave_unknown():
    avg = month_averages([0.25] * 8)
    # Nothing left between the July and September decisions, so neither move is known
    gap = avg.drop(pd.to_datetime(["2027-07-01", "2027-08-01", "2027-09-01"]))
    path = solve_rate_path(gap, DFF, DECISIONS)
    assert list(path.index) == [d for d in D2027 if d.month not in (7, 9)]
    assert (path["after"] - path["before"]).values == pytest.approx(0.25, abs=1e-6)
    assert solve_rate_path(avg, DFF.iloc[:0], DECISIONS).empty and solve_rate_path(avg.iloc[:0], DFF, DECISIONS).empty
    # A January decision with no February contract rests on 4 days, so it is too noisy to show
    january = pd.DataFrame([100 - avg.iloc[:2]], index=[TODAY])
    assert futures_odds(january, DFF, DECISIONS, TODAY).empty


@pytest.mark.parametrize("move, expected", [
    (0.05, {"hold": 0.8, "hike 25": 0.2}),            # the spec's example: 4.13% before, 4.18% implied
    (0.0, {"hold": 1.0}), (0.25, {"hike 25": 1.0}), (-0.10, {"hold": 0.6, "cut 25": 0.4}),
    (0.375, {"hike 25": 0.5, "hike 50+": 0.5}), (-0.9, {"cut 50+": 1.0}), (0.75, {"hike 50+": 1.0})])
def test_split_move(move, expected):
    odds = split_move(move)
    assert tuple(odds) == OUTCOMES and sum(odds.values()) == pytest.approx(1)
    assert {o: p for o, p in odds.items() if p > 1e-9} == pytest.approx(expected)


def test_old_futures_prices_are_not_used():
    assert not futures_odds(closes(), DFF, DECISIONS, TODAY + pd.Timedelta(days=4)).empty
    assert futures_odds(closes(), DFF, DECISIONS, TODAY + pd.Timedelta(days=5)).empty


def test_brief_futures_line_is_unchanged(monkeypatch):
    asked = []
    prices = pd.Series([95.3, 95.29], index=pd.to_datetime(["2026-12-23", "2026-12-24"]))
    monkeypatch.setattr(market_data, "fetch_closes", lambda tickers, start=None: asked.append((tickers, start)) or {t: prices for t in tickers})
    label, rate = data.fetch_fed_path(pd.Timestamp("2026-12-26"))
    assert (label, asked) == ("Dec 2027", [(["ZQZ27.CBT"], "2025-12-26")]) and list(rate) == pytest.approx([4.70, 4.71])
    contracts = data.fetch_fed_futures(pd.Timestamp("2026-12-26"))
    assert len(contracts) == 13 and list(contracts)[:2] == ["ZQZ26.CBT", "ZQF27.CBT"]
    assert [data.fed_futures_month(t) for t in contracts] == list(pd.date_range("2026-12-01", periods=13, freq="MS"))


# ---------- Kalshi

@pytest.mark.parametrize("words, outcome", [
    ("Hike of more than 25", "hike 50+"), ("Hike of >25", "hike 50+"), ("Hike of 25", "hike 25"), ("Hike of 0", "hold"),
    ("Cut of 25", "cut 25"), ("Cut of more than 25", "cut 50+"), ("Cut of >25", "cut 50+")])
def test_decision_rules_map_to_outcomes(words, outcome):
    rule = f"If the Federal Reserve does a {words}bps on June 09, 2027, then the market resolves to Yes."
    assert kalshi.map_market(rule) == (pd.Timestamp("2027-06-09"), {"outcome": outcome})


def test_ladder_rule_and_unknown_rules():
    rule = kalshi_markets("KXFED")[0]["rules_primary"]
    assert kalshi.map_market(rule) == (pd.Timestamp("2027-01-27"), {"above": 3.5})
    for changed in (rule.replace("greater than", "at least"), rule.replace("upper bound", "lower bound"),
                    "If the Federal Reserve does a Cut of 0bps on June 09, 2027, then the market resolves to Yes."):
        with pytest.raises(ValueError, match="unrecognized"):
            kalshi.map_market(changed)


def test_ask_comes_from_the_best_no_bid():
    market = kalshi_markets("KXFEDDECISION")[0] | {"yes_bid_dollars": "0.3300", "no_bid_dollars": "0.6300", "yes_ask_dollars": "0.9900"}
    quote = kalshi.to_quote(market)
    assert (quote["bid"], quote["ask"], quote["event_key"]) == (0.33, 0.37, "FOMC-2027-01-27")
    assert kalshi.to_quote(market | {"no_bid_dollars": None})["ask"] is None


@pytest.mark.parametrize("bid, ask, mid", [
    (0.33, 0.37, 0.35), (0.50, 0.60, 0.55), (0.50, 0.61, None), (None, 0.4, None), (0.4, None, None), (np.nan, 0.4, None),
    (0.0, 0.01, 0.005), (0.0, 1.0, None), (0.98, 1.0, 0.99), (0.5, 0.4, None)])
def test_midpoint_rejects_unusable_quotes(bid, ask, mid):
    assert midpoint(bid, ask) == (pytest.approx(mid) if mid is not None else None)


def test_pages_are_followed(monkeypatch):
    class Page:
        def __init__(self, cursor):
            self.cursor = cursor

        def raise_for_status(self):
            pass

        def json(self):
            return {"markets": [{"ticker": self.cursor}], "cursor": {"": "a", "a": "b", "b": ""}[self.cursor]}

    monkeypatch.setattr(kalshi.requests, "get", lambda url, params, timeout: Page(params.get("cursor", "")))
    assert [m["ticker"] for m in kalshi.fetch_markets("KXFED")] == ["", "a", "b"]


def test_kalshi_odds_scale_to_one_and_keep_the_raw_sum():
    odds, problems = kalshi_odds(quotes())
    assert list(odds.index) == list(D2027) and not problems
    assert odds[list(OUTCOMES)].sum(axis=1).values == pytest.approx(1)
    assert odds["raw_sum"].iloc[0] == pytest.approx(0.005 + 0.06 + 0.81 + 0.11 + 0.015)
    assert odds["hold"].iloc[0] == pytest.approx(0.81 / odds["raw_sum"].iloc[0])


def test_one_unusable_market_leaves_the_decision_out():
    markets = kalshi_markets("KXFEDDECISION")
    markets[1]["no_bid_dollars"] = "0.5000"  # 0.10 / 0.50
    odds, problems = kalshi_odds(quotes(markets))
    assert problems == {D2027[0]: "no usable quote for hike 25"} and list(odds.index) == list(D2027[1:])


def test_ladder_gives_the_next_decision():
    odds = ladder_odds(quotes(), D2027[0], 4.25)
    assert [odds[o] for o in OUTCOMES] == pytest.approx([0.03, 0.05, 0.80, 0.10, 0.02])
    assert ladder_odds(quotes(), D2027[0], 6.0) is None


# ---------- the tab

def test_view_combines_sources_and_flags_disagreement():
    view = build_fed_view(closes(), DFF, UPPER, {NOW - timedelta(hours=1): quotes()}, DECISIONS, NOW)
    assert list(view.odds) == list(D2027) and not view.notes
    assert set(view.odds[D2027[0]]) == {FUTURES, KALSHI, LADDER} and set(view.odds[D2027[1]]) == {FUTURES, KALSHI}
    for sources in view.odds.values():
        for odds in sources.values():
            assert sum(odds[o] for o in OUTCOMES) == pytest.approx(1)
    assert view.disagree(D2027[0])  # futures: 100% hold, Kalshi: 81%
    table = odds_table(view)
    assert len(table) == 17 and table.loc[0, "Hold, 1-week change"] == pytest.approx(0)
    assert len(odds_history(view, FUTURES, D2027[0], "hold")) == 10  # trading days with an earlier known rate


def test_disagreement_is_more_than_ten_points():
    a = dict(zip(OUTCOMES, (0, 0, 0.5, 0.5, 0)))
    assert not sources_disagree(a, dict(zip(OUTCOMES, (0, 0, 0.6, 0.4, 0))))
    assert sources_disagree(a, dict(zip(OUTCOMES, (0, 0, 0.61, 0.39, 0))))


def test_either_source_can_be_missing_or_stale():
    none = pd.DataFrame()
    only_futures = build_fed_view(closes(), DFF, UPPER, {}, DECISIONS, NOW)
    assert {s for o in only_futures.odds.values() for s in o} == {FUTURES} and "Kalshi" in only_futures.notes[0]
    only_kalshi = build_fed_view(none, DFF, UPPER, {NOW: quotes()}, DECISIONS, NOW)
    assert {s for o in only_kalshi.odds.values() for s in o} == {KALSHI, LADDER} and "Futures" in only_kalshi.notes[0]
    stale = build_fed_view(closes(), DFF, UPPER, {NOW - timedelta(hours=25): quotes()}, DECISIONS, NOW)
    assert {s for o in stale.odds.values() for s in o} == {FUTURES} and "over 24 hours old" in stale.notes[0]
    later = NOW + timedelta(days=6)
    old = build_fed_view(closes(), DFF, UPPER, {later: quotes()}, DECISIONS, later)
    assert {s for o in old.odds.values() for s in o} == {KALSHI, LADDER} and "too old" in old.notes[0]
    assert not build_fed_view(none, DFF, UPPER, {}, DECISIONS, NOW).odds


def test_a_market_on_a_day_the_fed_does_not_meet_is_left_out():
    # Kalshi lists December 8, 2027 where the Fed's calendar has November 17
    moved = [m | {"rules_primary": m["rules_primary"].replace("November 17", "December 08")} for m in kalshi_markets("KXFEDDECISION")]
    view = build_fed_view(closes(), DFF, UPPER, {NOW: quotes(moved)}, DECISIONS, NOW)
    assert set(view.odds[D2027[-1]]) == {FUTURES} and pd.Timestamp("2027-12-08") not in view.odds
    assert any("Dec 08, 2027" in n for n in view.notes)


def test_ladder_waits_for_the_new_target_after_a_decision():
    after = pd.Timestamp("2027-01-28 15:00", tz="UTC")
    view = build_fed_view(pd.DataFrame(), DFF, UPPER, {after: quotes()}, DECISIONS, after)
    assert list(view.odds)[0] == D2027[1] and LADDER not in view.odds[D2027[1]]


def test_scenarios_tab_without_an_archive(fake_fred, offline_markets, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path / "none"))
    at = run_app()
    assert "Fed Odds" in [h.value for h in at.header] and any("MACRO_DATA_DIR" in i.value for i in at.info)
    assert not (tmp_path / "none").exists()


def test_scenarios_tab_reads_the_archive(fake_fred, offline_markets, monkeypatch, tmp_path):  # noqa: F811
    today = pd.Timestamp.today().normalize()
    if not (DECISIONS > today).any() or not (D2027 > today).any():
        pytest.skip("the fake quotes cover 2027 only")
    conn = store.connect(tmp_path)
    for ticker, s in fed_futures(today).items():
        store.add_observations(conn, ticker, s, "yahoo")
    recent = pd.date_range(today - pd.Timedelta(days=90), today - pd.Timedelta(days=1))
    store.add_observations(conn, "DFF", pd.Series(4.14, index=recent), "fred")
    store.add_observations(conn, "DFEDTARU", pd.Series(4.25, index=recent), "fred")
    store.add_quotes(conn, "kalshi", quotes().to_dict("records"))
    conn.close()
    monkeypatch.setenv("MACRO_DATA_DIR", str(tmp_path))
    at = run_app()
    assert not at.error
    assert any("Sources disagree" in w.value for w in at.warning)
    assert any(c.value.startswith("Futures prices: close of") and "Kalshi quotes: 0 hours old" in c.value for c in at.caption)
    assert [s.value for s in at.selectbox if s.label == "Outcome"] == ["hold"]
    table = next(d.value for d in at.dataframe if "Source" in d.value.columns)
    assert {"Futures", "Kalshi"} <= set(table["Source"])
