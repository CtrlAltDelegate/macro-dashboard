"""The email's "Strengths and weaknesses" and "What the Fed plans" sections."""
import logging

import numpy as np
import pandas as pd
import pytest

import ai_summary
import brief_content
import config
import send_brief
from models import market_areas
from models.market_areas import areas_text, find_areas, last_close
from test_send_brief import offline  # noqa: F401  (fixture)

DAY = pd.Timestamp("2026-12-29")
DAYS = pd.bdate_range("2016-01-01", "2026-12-28")


def _prices(last_quarter: dict[str, float], days=DAYS) -> dict[str, pd.Series]:
    """Funds that wobble around the index, then move by the given % over the last 63 trading days."""
    out = {}
    for i, ticker in enumerate(["SPY", "RSP", *config.MARKET_AREAS]):
        s = pd.Series(100.0 + (0 if ticker == "SPY" else 3 * np.sin(np.arange(len(days)) / 40 + i)), index=days)
        s.iloc[-63:] = s.iloc[-64] * (1 + last_quarter.get(ticker, 0) / 100 * np.arange(1, 64) / 63)
        out[ticker] = s
    return out


def test_ranks_areas_against_the_index_and_their_own_past():
    m = find_areas(_prices({"SPY": -4, "RSP": 4, "XLU": 20, "XLP": 15, "XLRE": 12, "XLE": 11, "SMH": -30, "XLK": -20}), DAYS[-1], DAY)
    assert [a.name for a in m.strong] == ["Utilities", "Consumer staples", "Real estate"]
    assert [a.name for a in m.weak] == ["Semiconductors", "Technology"]
    assert m.strong[0].versus_index == pytest.approx((1.20 / 0.96 - 1) * 100) and m.strong[0].rank == 100
    text = areas_text(m)
    assert "through Dec 28" in text and "Utilities +25.0% (strongest in 10 years)" in text and "(weakest in 10 years)" in text
    assert "S&P 500 is down 4.0% and the average stock in it is up 4.0%, so the biggest companies are doing worse" in text
    assert "Defensive areas (Utilities, Consumer staples) lead" in text and "not what comes next" in text


def test_a_normal_market_says_nothing_stands_out(monkeypatch):
    monkeypatch.setattr(market_areas, "UNUSUAL", 101)
    text = areas_text(find_areas(_prices({}), DAYS[-1], DAY))
    assert "Nothing stands out" in text and "Strong:" not in text and "big and small names are moving together" in text


def test_one_sided_market_and_index_led_by_big_companies():
    text = areas_text(find_areas(_prices({"SPY": 10, "RSP": 2} | {t: 10 for t in config.MARKET_AREAS} | {"KRE": -5}), DAYS[-1], DAY))
    assert "leaning on its biggest companies" in text and "Weak: Regional banks" in text


def test_area_without_a_current_price_is_named_not_guessed():
    prices = _prices({"XLE": 30})
    prices["XLE"] = prices["XLE"].iloc[:-10]
    del prices["XLK"]
    prices["XLC"] = prices["XLC"].iloc[-300:]           # too new to rank
    m = find_areas(prices, DAYS[-1], DAY)
    assert set(m.not_loaded) == {"Energy", "Technology", "Communications"}
    assert "Energy" not in [a.name for a in m.strong] and "Could not load: Technology, Energy, Communications." in areas_text(m)


def test_old_or_missing_index_prices_give_no_section():
    prices = _prices({})
    assert find_areas(prices, DAYS[-1], DAY + pd.Timedelta(days=5)) is None
    assert find_areas({k: v for k, v in prices.items() if k != "SPY"}, DAYS[-1], DAY) is None and find_areas({}, DAYS[-1], DAY) is None


def test_unfinished_day_is_left_out():
    assert last_close(pd.Timestamp("2026-12-29 15:00", tz="UTC")) == pd.Timestamp("2026-12-28")   # 10 AM Eastern
    assert last_close(pd.Timestamp("2026-12-29 22:30", tz="UTC")) == pd.Timestamp("2026-12-29")
    assert find_areas(_prices({}), pd.Timestamp("2026-12-25"), DAY).as_of == pd.Timestamp("2026-12-25")


def _versions(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["obs_date", "value", "realtime_start", "realtime_end"])


NOW = "9999-12-31"
RATE = _versions(("2026-01-01", 3.9, "2026-09-16", "2026-12-08"), ("2026-01-01", 4.1, "2026-12-09", NOW),
                 ("2027-01-01", 4.1, "2026-09-16", "2026-12-08"), ("2027-01-01", 4.6, "2026-12-09", NOW),
                 ("2028-01-01", 4.1, "2026-12-09", NOW), ("2029-01-01", 3.6, "2026-12-09", NOW))
PROJECTIONS = {"RATE": RATE, "CORE_INFLATION": _versions(("2027-01-01", 2.7, "2026-12-09", NOW)),
               "UNEMPLOYMENT": _versions(("2027-01-01", 4.2, "2026-12-09", NOW))}
LONGER = pd.Series([3.2, 3.4], index=pd.to_datetime(["2026-09-16", "2026-12-09"]))


def _target(end="2026-12-29"):
    upper = pd.Series(4.0, index=pd.date_range("2026-09-17", end))
    upper["2026-12-10":] = 4.25
    return upper - 0.25, upper


def test_fed_plans():
    assert brief_content.last_decision_line(*_target(), DAY) == (
        "Latest decision (Dec 9): the Fed raised its target rate by 0.25 points to 4.00% to 4.25%. Next decision: Jan 27.")
    text = "\n".join(brief_content.projection_lines(PROJECTIONS, LONGER, *_target(), DAY))
    assert "4.6% at the end of 2027 and 4.1% at the end of 2028, and 3.4% in the longer run, compared with about 4.1% today" in text
    assert "about two quarter-point hikes in 2027, then about two quarter-point cuts in 2028" in text
    assert "estimate for 2027 went up from 4.1% to 4.6%" in text
    assert "core inflation of 2.7%" in text and "unemployment of 4.2%" in text and "not promises" in text


def test_projections_are_the_ones_known_that_day():
    """An edition dated before December's projections must not show them. With a decision left, this year still counts."""
    day = pd.Timestamp("2026-11-20")
    text = "\n".join(brief_content.projection_lines(PROJECTIONS, LONGER, *_target("2026-11-20"), day))
    assert "Sep 16 projections" in text and "3.9% at the end of 2026 and 4.1% at the end of 2027, and 3.2%" in text
    assert "little change by the end of 2026" in text and "4.6" not in text and "Change of plan" not in text


def test_decision_not_yet_in_the_data_is_said():
    line = brief_content.last_decision_line(*_target("2027-01-27"), pd.Timestamp("2027-01-28"))
    assert "Latest decision (Dec 9)" in line and "result of its Jan 27 meeting is not in the data yet" in line and "Next decision: Mar 17" in line


def test_missing_fed_data_gives_no_lines():
    none = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    assert brief_content.last_decision_line(none, none, DAY) == ""
    assert brief_content.projection_lines({}, LONGER, *_target(), DAY) == [] == brief_content.projection_lines(PROJECTIONS, none, *_target(), DAY)
    only_rate = "\n".join(brief_content.projection_lines({"RATE": RATE}, LONGER, *_target(), DAY))
    assert "4.6%" in only_rate and "economy" not in only_rate


def test_failed_projections_do_not_log_the_key(monkeypatch, caplog):
    from data import fred_data

    def boom(series_id):
        raise RuntimeError("https://api.stlouisfed.org/?api_key=SECRETKEY")

    monkeypatch.setattr(fred_data, "fetch_vintages", boom)
    monkeypatch.setattr(fred_data, "RETRY_DELAYS", ())
    with caplog.at_level(logging.DEBUG):
        assert fred_data.fetch_fed_projections() == {}
    assert "FEDTARMD" in caplog.text and "SECRETKEY" not in caplog.text


def test_email_carries_both_sections_and_the_ai_sees_them(offline, monkeypatch):  # noqa: F811
    seen = {}
    monkeypatch.setattr(ai_summary, "generate_brief_interpretation", lambda r, *a, **k: seen.update(r))
    brief = send_brief.gather("5y", with_pdf=False)
    text, page = send_brief.render_text(brief), send_brief.render_html(brief)
    assert text.index("STRENGTHS AND WEAKNESSES") < text.index("WHAT THE FED PLANS") < text.index("RATES AND BORROWING")
    assert "<h3>Strengths and weaknesses</h3>" in page and "S&amp;P 500" in page and "<h3>What the Fed plans</h3>" in page
    assert seen["strengths_and_weaknesses"] == brief["strengths"] and seen["fed_plans"] == brief["fed_plans"]


def test_email_names_the_sections_it_could_not_build(offline, monkeypatch):  # noqa: F811
    import data
    import fakes
    usual = data.fetch_closes
    monkeypatch.setattr(data, "fetch_closes", lambda t, *a, **k: {} if "SPY" in t else usual(t, *a, **k))
    monkeypatch.setattr(data, "fetch_fed_projections", dict)
    monkeypatch.delitem(fakes.FRED_SERIES, "DFEDTARU")
    text = send_brief.render_text(send_brief.gather("5y", with_pdf=False))
    assert "Could not load: Strengths and weaknesses; Fed's latest decision; Fed officials' projections." in text
    assert "STRENGTHS AND WEAKNESSES" not in text and "WHAT THE FED PLANS" not in text
