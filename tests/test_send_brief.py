import email
import json
import logging

import numpy as np
import pandas as pd
import pytest

import ai_summary
import brief_content
import config
import send_brief


@pytest.mark.parametrize("today,expected", [
    ("2026-11-16", "2026-11-13"),  # Mon → Fri
    ("2026-11-18", "2026-11-16"),  # Wed → Mon
    ("2026-11-20", "2026-11-18"),  # Fri → Wed
    ("2026-11-21", "2026-11-20"),  # Sat → Fri
])
def test_previous_brief_day(today, expected):
    assert brief_content.previous_brief_day(pd.Timestamp(today)) == pd.Timestamp(expected)


@pytest.mark.parametrize("utc,scheduled,expected", [
    ("2026-12-10 00:28", True, "2026-12-09"),   # Wed evening Eastern, already Thursday in UTC
    ("2026-12-12 02:58", True, "2026-12-11"),   # Fri evening Eastern
    ("2026-12-15 07:13", True, "2026-12-14"),   # Monday's run, started 2 AM Tuesday Eastern
    ("2026-12-25 16:56", True, "2026-12-25"),
    ("2026-12-15 17:00", False, "2026-12-15"),  # run by hand: the actual day
])
def test_edition_date_survives_late_runs(utc, scheduled, expected):
    assert brief_content.edition_date(pd.Timestamp(utc, tz="UTC"), scheduled=scheduled) == pd.Timestamp(expected)


def _brief(ai=True, moved=True):
    return {
        "date": "2026-11-16",
        "since": pd.Timestamp("2026-11-13"),
        "snapshot": {"score": 41.2, "zone": "Moderate Risk",
                     "rows": [("Macro Risk", "41/100 (percentile vs. last 10 years): Moderate Risk"),
                              ("Same score, short view", "90/100 (percentile vs. last 12 months)")]},
        "moved": [{"signal": "Junk bond spread (HY)", "now": "4.25%", "change": "+12bp", "week": "+20bp",
                   "size_vs_typical": "large", "direction": "riskier", "gloss": "rising = stress"},
                  {"signal": "VIX", "now": "16.0", "change": "+0.10", "week": "-0.20", "size_vs_typical": "small",
                   "direction": "riskier", "gloss": ""}] if moved else [],
        "same": [{"signal": "Initial jobless claims, week ended Nov 7", "now": "181K", "as_of": "2026-11-07"}],
        "stale": [{"signal": "Prime rate", "now": "7.25%", "as_of": "2026-11-12"}],
        "watchlist": {"flagged": [{"signal": "Bitcoin", "now": "$50,108", "change": "-9.0%", "week": "-14.0%",
                                   "why": "bigger move than usual"}],
                      "funds": "Funds rose about 1.5% since Fri Nov 13 (4 moved together, +1.0% to +1.6%)",
                      "also": [{"signal": "Ethereum", "week": "-4.0%"}], "quiet": 14, "unpriced": []},
        "rates": brief_content.borrowing_line(7.25),
        "headlines": [{"title": "Fed holds <rates>", "source": "Reuters", "date": "2026-11-15",
                       "link": "https://example.com/a", "summary": "Steady."},
                      {"title": "Unused story", "source": "NPR", "link": "https://example.com/b", "summary": "x"}],
        "lead": {"what_changed": "Credit widened.", "what_it_means": "Lenders are warier.",
                 "headlines_used": "1"} if moved else {},
        "lead_is_ai": ai,
        "signals": [],
        "pdf": b"%PDF-1.4 fake",
    }


def test_message_leads_with_interpretation_and_has_pdf():
    msg = send_brief.build_message(_brief(), "me@example.com", "me@example.com")
    assert msg["Subject"] == "[Macro Brief] 2026-11-16 - Macro Risk 41/100, percentile vs. last 10 years (Moderate Risk)"
    assert email.message_from_bytes(bytes(msg)).is_multipart()   # serializes cleanly
    msg_text = msg.get_body(("plain",)).get_content()
    msg_html = msg.get_body(("html",)).get_content()
    for body in (msg_text, msg_html):
        assert body.index("Credit widened.") < body.index("Lenders are warier.") < body.index("+12bp")
        assert body.index("+12bp") < body.index("No new data since the last edition: Prime rate: 7.25% (Nov 12).")
        assert "up to 10.25% today" in body and "Bitcoin" in body and "not financial advice" in body
        assert "percentile vs. last 10 years" in body
        assert "New reading, same value: Initial jobless claims, week ended Nov 7: 181K." in body
        assert "Also moved 3% or more this week: Ethereum -4.0%; 14 others within normal range." in body
        assert "https://example.com/a" in body and "Steady." not in body and "Unused story" not in body
    assert "WHAT MOVED SINCE FRI NOV 13" in msg_text
    assert "&lt;rates&gt;" in msg_html                      # headlines are escaped
    assert "color:#888'><td>VIX" in msg_html and "font-weight:bold'><td>Junk" in msg_html
    atts = list(msg.iter_attachments())
    assert [a.get_filename() for a in atts] == ["macro-brief-2026-11-16.pdf"]


def test_nothing_new_is_one_line_and_no_table():
    text = send_brief.render_text(_brief(moved=False))
    assert "No tracked reading has moved since the last edition (Fri Nov 13)." in text
    assert "WHAT MOVED" not in text and "No new data since" not in text


def test_rule_based_lead_is_labeled():
    assert "rule-based" in send_brief.render_text(_brief(ai=False))
    assert "rule-based" not in send_brief.render_text(_brief())


@pytest.fixture
def offline(fake_fred, no_ai, monkeypatch, tmp_path):
    """gather() with synthetic FRED and Yahoo data, no headlines, and its own cache and exports folders."""
    import data
    import fakes
    import news
    idx = pd.bdate_range("2024-01-01", pd.Timestamp.today().normalize())

    def closes(tickers, start=None, *, private=False):
        return {t: pd.Series(100 + 5 * np.sin(np.arange(len(idx)) / 9 + i), index=idx) for i, t in enumerate(tickers)}

    monkeypatch.setattr(data, "fetch_closes", closes)
    monkeypatch.setattr(data, "fetch_profiles", lambda tickers: {})
    monkeypatch.setattr(data, "fetch_fed_projections", fakes.fed_projections)
    monkeypatch.setattr(data, "fetch_fed_path", lambda day, months_ahead=12: ("Dec 2027", closes(["ZQ"])["ZQ"] / 25))
    monkeypatch.setattr(news, "fetch_recent_macro_news", lambda **k: [])
    monkeypatch.setattr(send_brief.fred_data, "RETRY_DELAYS", ())   # main() changes it; this restores it
    monkeypatch.setattr(send_brief.fred_data.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.delenv("WATCHLIST", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    return tmp_path


def test_gather_offline(offline):
    brief = send_brief.gather("5y", with_pdf=False)
    text = send_brief.render_text(brief)
    assert text.startswith("MACRO BRIEF") and "(percentile vs. last 10 years)" in text
    for name in ("Initial jobless claims", "US dollar index (DXY)", "Oil (WTI futures)", "Gold", "WATCHLIST",
                 "Prime rate", "10Y real yield (TIPS)", "Fed funds priced for Dec 2027", "Yield curve (10Y-2Y)"):
        assert name in text, name
    for cut in ("10Y – 3M", "10Y-3M", "Broad", "Investment-grade", "IG OAS"):
        assert cut not in text, cut
    assert "10Y term premium" in text
    assert "Score caution" not in text                      # all six inputs present


def test_pdf_leaves_out_dashboard_only_charts(offline, monkeypatch):
    import data
    import fakes
    import pdf_report
    import plotly_export
    seen = []
    monkeypatch.setattr(data, "fetch_rotation_ladder_data", fakes.ladder_ratios)
    monkeypatch.setattr(plotly_export, "export_plotly_to_png_or_error", lambda *a, **k: (None, "off"))
    monkeypatch.setattr(pdf_report, "build_dashboard_pdf", lambda secs, **k: seen.extend(secs) or b"%PDF")
    assert send_brief.gather("5y")["pdf"] == b"%PDF"
    titles = [s["title"] for s in seen[1:]]
    assert "Stock Market Pressure" not in titles and "Rotation Ladder" not in titles and len(titles) == 7
    credit = next(s["fig"] for s in seen[1:] if s["title"] == "Credit Spreads")
    assert not any("IG" in (t.name or "") for t in credit.data)


def test_second_edition_shows_only_what_is_new(offline):
    """Same data next time: one line, no table, no monthly filler."""
    today = pd.Timestamp.today().normalize()
    first = send_brief.gather("5y", with_pdf=False, day=today)
    assert first["moved"]
    brief_content.save_edition(first["date"], first["signals"])
    again = send_brief.gather("5y", with_pdf=False, day=today + pd.Timedelta(days=2))
    assert again["moved"] == [] and again["since"] == today
    text = send_brief.render_text(again)
    assert "No tracked reading has moved" in text and "CPI" not in text and "Sahm" not in text


def test_monthly_release_appears_once(offline):
    today = pd.Timestamp.today().normalize()
    first = send_brief.gather("5y", with_pdf=False, day=today)
    brief_content.save_edition(first["date"], first["signals"])
    state = json.loads(brief_content.state_path().read_text())
    state["editions"][0]["readings"]["CPI YoY"] = {"as_of": "2020-01-01", "value": 2.0}
    brief_content.state_path().write_text(json.dumps(state))
    brief = send_brief.gather("5y", with_pdf=False, day=today + pd.Timedelta(days=2))
    assert [m["signal"] for m in brief["moved"]] == ["CPI inflation, year over year"]


def test_damaged_or_missing_state_is_ignored(offline):
    day = pd.Timestamp("2026-12-25")
    assert brief_content.load_last_edition(day) is None
    brief_content.state_path().parent.mkdir(parents=True)
    brief_content.state_path().write_text("{broken")
    assert brief_content.load_last_edition(day) is None


def test_missing_score_input_is_flagged(offline, monkeypatch):
    import fakes
    monkeypatch.delitem(fakes.FRED_SERIES, "BAA10Y")
    assert "computed without: credit score" in send_brief.render_text(send_brief.gather("5y", with_pdf=False))


def test_private_watchlist_reaches_email_but_not_logs_or_state(offline, monkeypatch, capsys):
    monkeypatch.setenv("WATCHLIST", "zzpriv=Secret Co, ABC")
    assert config.watchlist() == {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "ZZPRIV": "Secret Co", "ABC": "ABC"}
    monkeypatch.setenv("SMTP_USER", "a@example.com")
    monkeypatch.setenv("BRIEF_TO", "b@example.com")
    import data
    usual = data.fetch_closes

    def jump(tickers, *args, **kwargs):  # only unusual moves are named, so make sure there is one whatever the date
        prices = usual(tickers, *args, **kwargs)
        if "ZZPRIV" in prices:
            prices["ZZPRIV"].iloc[-1] *= 1.2
        return prices

    monkeypatch.setattr(data, "fetch_closes", jump)
    sent = []
    monkeypatch.setattr(send_brief, "send", sent.append)
    assert send_brief.main(["--no-pdf", "--to", "b@example.com"]) == 0
    assert "Secret Co" in sent[0].get_body(("plain",)).get_content()
    logs = "".join(capsys.readouterr())
    state = brief_content.state_path().read_text()
    for private in ("ZZPRIV", "Secret Co", "ABC"):
        assert private not in logs and private not in state


def test_private_download_failure_is_not_logged(monkeypatch, caplog):
    from data import market_data

    def boom(tickers, **k):
        logging.getLogger("yfinance").error("Failed download: %s", tickers)
        raise RuntimeError("no data")

    monkeypatch.setattr(market_data.yf, "download", boom)
    assert market_data.fetch_closes(["ZZPRIV"], private=True) == {}
    assert "ZZPRIV" not in caplog.text
    market_data.fetch_closes(["GC=F"])
    assert "GC=F" in caplog.text                            # public tickers still log failures


def _prices(last: float, week_ago: float, before: float, daily: float, *, crypto=False) -> pd.Series:
    """Two years of prices whose usual daily move is `daily` %, ending Thu Dec 24 2026 (crypto: Fri Dec 25)."""
    idx = (pd.date_range if crypto else pd.bdate_range)("2025-01-01", "2026-12-25" if crypto else "2026-12-24")
    rng = np.random.default_rng(7)
    s = pd.Series(week_ago * np.exp((rng.normal(0, daily / 100, len(idx))).cumsum()), index=idx)
    s *= week_ago / s.asof(pd.Timestamp("2026-12-17"))
    s["2026-12-18":"2026-12-22"] = before
    s["2026-12-23":] = last
    return s


def test_watchlist_collapses_funds_and_surfaces_big_weeks():
    prices = {"F1": _prices(101.6, 100, 100, 0.6), "F2": _prices(101.5, 100, 100, 0.6),
              "F3": _prices(101.4, 100, 100, 0.6), "GOLDX": _prices(108, 100, 100, 1.0),
              "JUMP": _prices(105.1, 104.7, 100, 2.0), "SLIDE": _prices(90.5, 100, 91, 4.0),
              "MILD": _prices(104, 100, 104, 4.0), "CALM": _prices(100.2, 100, 100, 2.0)}
    names = {**{t: t for t in prices}, "GONE": "Gone Co"}
    kinds = {"F1": "ETF", "F2": "ETF", "F3": "MUTUALFUND", "GOLDX": "ETF"}
    w = brief_content.build_watchlist(prices, names, pd.Timestamp("2026-12-23"), kinds)
    flagged = {f["signal"]: f["why"] for f in w["flagged"]}
    assert flagged == {"GOLDX": "bigger move than usual", "JUMP": "bigger move than usual", "SLIDE": "big week"}
    assert w["funds"] == "Funds rose about 1.5% since Wed Dec 23 (3 moved together, +1.4% to +1.6%)"
    assert w["also"] == [{"signal": "MILD", "week": "+4.0%"}] and w["quiet"] == 1
    line = brief_content.watchlist_quiet_line(w)
    assert line == ("Also moved 3% or more this week: MILD +4.0%; 1 other within normal range; "
                    "no price found for Gone Co.")


def test_long_also_moved_line_is_capped():
    also = [{"signal": f"N{i}", "week": "+4.0%"} for i in range(9)]
    line = brief_content.watchlist_quiet_line({"flagged": [], "funds": "", "also": also, "quiet": 2, "unpriced": []})
    assert "N5 +4.0%; and 3 more; 2 others within normal range." in line and "N6" not in line


def test_reused_symbol_does_not_hide_moves():
    s = _prices(110, 100, 100, 1.0, crypto=True)
    s[:"2025-06-01"] /= 1000
    w = brief_content.build_watchlist({"C": s}, {"C": "Coin"}, pd.Timestamp("2026-12-23"), {"C": "CRYPTOCURRENCY"})
    assert [f["signal"] for f in w["flagged"]] == ["Coin"]


def test_fund_type_falls_back_to_the_name():
    assert brief_content.is_fund("Vanguard Something", "") and not brief_content.is_fund("Acme Corp", "")
    assert not brief_content.is_fund("Vanguard Something", "EQUITY") and brief_content.is_fund("Acme", "ETF")


def test_stock_prices_are_not_carried_across_days_the_market_was_closed(monkeypatch):
    """Downloaded with crypto, a stock has gaps on weekends and holidays; those are not new prices."""
    from data import market_data
    days = pd.date_range("2026-10-01", "2026-12-25")
    stock = pd.Series(100.0, index=days).where((days.weekday < 5) & (days != "2026-12-25"))
    frame = pd.concat({"ACME": pd.DataFrame({"Close": stock}),
                       "BTC-USD": pd.DataFrame({"Close": pd.Series(5e4, index=days)})}, axis=1)
    monkeypatch.setattr(market_data.yf, "download", lambda *a, **k: frame)
    closes = market_data.fetch_closes(["ACME", "BTC-USD"])
    assert closes["ACME"].index[-1] == pd.Timestamp("2026-12-24") and closes["ACME"].index.weekday.max() == 4
    assert closes["BTC-USD"].index[-1] == pd.Timestamp("2026-12-25")
    # Edition after a closed day: say so instead of reporting "unch"
    w = brief_content.build_watchlist({"ACME": closes["ACME"].where(closes["ACME"].index < "2026-12-21", 130.0)},
                                      {"ACME": "Acme"}, pd.Timestamp("2026-12-25"))
    assert w["flagged"][0]["change"] == "no new price"


def test_old_readings_are_never_given_to_the_ai_as_current(offline, monkeypatch):
    seen = {}
    monkeypatch.setattr(ai_summary, "generate_brief_interpretation", lambda r, *a, **k: seen.update(r))
    today = pd.Timestamp.today().normalize()
    first = send_brief.gather("5y", with_pdf=False, day=today)
    brief_content.save_edition(first["date"], first["signals"])
    state = json.loads(brief_content.state_path().read_text())
    state["editions"][0]["readings"]["VIX"] = {"as_of": "2020-01-01", "value": 40.0}
    brief_content.state_path().write_text(json.dumps(state))
    send_brief.gather("5y", with_pdf=False, day=today + pd.Timedelta(days=2))
    assert [m["signal"] for m in seen["moved"]] == ["VIX"]
    claims = next(r for r in seen["no_new_data"] if r["signal"].startswith("Initial jobless claims"))
    assert "dated 20" in claims["last_reading"]


def test_headline_filter_keeps_macro_and_drops_filler():
    import news
    keep = news.brief_filter()
    assert keep("Core inflation accelerated to a three-year high", "", "CNBC")
    assert keep("China warns of global economic chaos over US chip law", "It could cause a trade war.", "BBC Business")
    assert not keep("What to know about the affiliate link economy behind gift guide revenue", "Shop slop.", "NPR")
    assert not keep("Federal Reserve Board announces capital requirement for the largest banks", "", "Federal Reserve")
    assert keep("Minutes of the Federal Open Market Committee", "", "Federal Reserve")
    assert not keep("Is the stock market open on Christmas? Will the post office deliver?", "", "MarketWatch")
    assert not keep("Chipmakers rally as demand jumps", "Shares rose.", "CNBC")
    assert news.brief_filter({"Technology"})("Chipmakers rally as demand jumps", "Shares rose.", "CNBC")
    named = news.brief_filter(set(), {"Target"})
    assert named("Target wins supply deal", "", "CNBC") and not named("Banks target a deal", "", "CNBC")


def test_rate_lines():
    up = brief_content.rate_outlook(("Dec 2027", 4.71), 4.14)
    assert "0.57 points higher, so markets expect hikes" in up
    assert "expect cuts" in brief_content.rate_outlook(("Dec 2027", 3.5), 4.14)
    assert brief_content.rate_outlook(None, 4.14) == "" and brief_content.borrowing_line(None) == ""


def test_brief_prompt_asks_for_interpretation(monkeypatch):
    seen = {}
    monkeypatch.setattr(ai_summary, "_generate", lambda prompt, fields, *a: seen.update(p=prompt, f=fields))
    ai_summary.generate_brief_interpretation({"since": "2026-12-23", "moved": [{"signal": "VIX"}]}, [], "2026-12-25")
    assert "since the last edition on 2026-12-23" in seen["p"] and '"signal": "VIX"' in seen["p"]
    assert "never imply a fresh reading" in seen["p"]
    assert seen["f"][:3] == ("what_changed", "what_it_means", "what_did_not_change")


def test_dry_run_needs_no_smtp_and_records_nothing(offline, monkeypatch):
    monkeypatch.delenv("SMTP_USER", raising=False)
    assert send_brief.main(["--dry-run", "--no-pdf"]) == 0
    assert list((offline / "exports" / "brief").glob("*.eml"))
    assert not brief_content.state_path().exists()          # a dry run must not hide news from the next real edition


def test_dry_run_output_has_no_real_addresses(offline, monkeypatch):
    """Dry-run files become public workflow artifacts, so they must not contain the real addresses."""
    monkeypatch.setenv("SMTP_USER", "real.sender@gmail.com")
    monkeypatch.setenv("BRIEF_TO", "real.inbox@gmail.com")
    assert send_brief.main(["--dry-run", "--no-pdf"]) == 0
    for f in (offline / "exports" / "brief").iterdir():
        text = f.read_bytes().decode("utf-8", "replace")
        assert "real.sender" not in text and "real.inbox" not in text, f.name
    sent = []
    monkeypatch.setattr(send_brief, "send", sent.append)
    assert send_brief.main(["--no-pdf"]) == 0                 # a real send still uses the real addresses
    assert sent[0]["From"] == "real.sender@gmail.com" and sent[0]["To"] == "real.inbox@gmail.com"


def test_unloaded_readings_are_named(offline, monkeypatch):
    import data.fred_data as fred_data
    import fakes
    monkeypatch.setattr(fred_data, "RETRY_DELAYS", ())
    assert send_brief.gather("5y", with_pdf=False)["missing"] == []
    for series in ("DGS10", "ICSA"):
        monkeypatch.delitem(fakes.FRED_SERIES, series)
    seen = {}
    monkeypatch.setattr(ai_summary, "generate_brief_interpretation", lambda r, *a, **k: seen.update(r))
    brief = send_brief.gather("5y", with_pdf=False)
    line = "Could not load: 10Y Treasury yield; Initial jobless claims."
    assert line in send_brief.render_text(brief) and line in send_brief.render_html(brief)
    assert seen["could_not_load"] == ["10Y Treasury", "Jobless Claims"]


def test_total_fred_outage_sends_nothing(offline, monkeypatch, capsys):
    import data.fred_data as fred_data
    import fakes
    monkeypatch.setattr(fred_data.time, "sleep", lambda s: None)
    monkeypatch.setattr(fred_data, "RETRY_DELAYS", ())
    monkeypatch.setattr(fakes, "FRED_SERIES", {})
    monkeypatch.setenv("SMTP_USER", "a@example.com")
    monkeypatch.setattr(send_brief, "send", lambda msg: pytest.fail("sent an empty brief"))
    assert send_brief.main(["--no-pdf", "--to", "b@example.com"]) == 1
    assert "no FRED data" in capsys.readouterr().err and not brief_content.state_path().exists()


def test_missing_reading_keeps_its_last_reported_value(offline):
    sig = lambda label, v: brief_content.Signal(label, pd.Series([v], index=[pd.Timestamp("2026-12-22")]), "%", True)
    brief_content.save_edition("2026-12-23", [sig("VIX", 15.0), sig("HY OAS", 3.0)])
    brief_content.save_edition("2026-12-25", [sig("VIX", 16.0)], ["HY OAS"])
    readings = brief_content.load_last_edition(pd.Timestamp("2026-12-28"))["readings"]
    assert readings["HY OAS"]["value"] == 3.0 and readings["VIX"]["value"] == 16.0


def test_scheduled_edition_is_sent_once(offline, monkeypatch, capsys):
    import data.fred_data as fred_data
    monkeypatch.setattr(fred_data, "RETRY_DELAYS", ())
    monkeypatch.setenv("SMTP_USER", "a@example.com")
    sent = []
    monkeypatch.setattr(send_brief, "send", sent.append)
    args = ["--no-pdf", "--to", "b@example.com"]
    assert send_brief.main(args + ["--scheduled"]) == 0 and len(sent) == 1
    assert send_brief.main(args + ["--scheduled"]) == 0 and len(sent) == 1
    assert "already went out" in capsys.readouterr().out
    assert send_brief.main(args) == 0 and len(sent) == 2     # run by hand: always sends


def test_failed_downloads_are_retried(monkeypatch):
    from data import fred_data, market_data
    waits, calls = [], []
    monkeypatch.setattr(fred_data.time, "sleep", waits.append)
    monkeypatch.setattr(fred_data, "RETRY_DELAYS", (2, 8))

    class Flaky:
        def get_series(self, series_id, observation_start=None):
            calls.append(series_id)
            if len(calls) < 3:
                raise ValueError("Internal Server Error")
            return pd.Series([1.0], index=[pd.Timestamp("2026-12-24")])

    assert len(fred_data._fetch_or_empty(Flaky(), "DGS10", None)) == 1 and waits == [2, 8]
    asked = []

    def download(tickers, start):
        asked.append(list(tickers))
        got = tickers[:1]
        return pd.concat({t: pd.DataFrame({"Close": [5.0]}, index=[pd.Timestamp("2026-12-24")]) for t in got}, axis=1)

    monkeypatch.setattr(market_data, "_download", download)
    assert set(market_data.fetch_closes(["A", "B"])) == {"A", "B"} and asked == [["A", "B"], ["B"]]
