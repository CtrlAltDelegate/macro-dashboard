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
        "unchanged": [{"signal": "Prime rate", "now": "7.25%"}],
        "watchlist": [{"signal": "Bitcoin", "now": "$50,108", "change": "-9.0%", "week": "-14.0%", "relevant": True},
                      {"signal": "Ethereum", "now": "$1,600", "change": "+0.1%", "week": "+1.0%", "relevant": False}],
        "rates": brief_content.borrowing_line(7.25),
        "headlines": [{"title": "Fed holds <rates>", "source": "Reuters", "date": "2026-11-15",
                       "link": "https://example.com/a", "summary": "Steady."}],
        "lead": {"what_changed": "Credit widened.", "what_it_means": "Lenders are warier."} if moved else {},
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
        assert body.index("+12bp") < body.index("Unchanged or no new data: Prime rate: 7.25%")
        assert "up to 10.25% today" in body and "Bitcoin" in body and "not financial advice" in body
        assert "percentile vs. last 10 years" in body
    assert "WHAT MOVED SINCE FRI NOV 13" in msg_text
    assert "&lt;rates&gt;" in msg_html                      # headlines are escaped
    assert "color:#888'><td>VIX" in msg_html and "font-weight:bold'><td>Junk" in msg_html
    atts = list(msg.iter_attachments())
    assert [a.get_filename() for a in atts] == ["macro-brief-2026-11-16.pdf"]


def test_nothing_new_is_one_line_and_no_table():
    text = send_brief.render_text(_brief(moved=False))
    assert "No tracked reading has moved since the last edition (Fri Nov 13)." in text
    assert "WHAT MOVED" not in text and "Unchanged or no new data" not in text


def test_rule_based_lead_is_labeled():
    assert "rule-based" in send_brief.render_text(_brief(ai=False))
    assert "rule-based" not in send_brief.render_text(_brief())


@pytest.fixture
def offline(fake_fred, no_ai, monkeypatch, tmp_path):
    """gather() with synthetic FRED and Yahoo data, no headlines, and its own cache and exports folders."""
    import data
    import news
    idx = pd.bdate_range("2024-01-01", pd.Timestamp.today().normalize())

    def closes(tickers, start=None, *, private=False):
        return {t: pd.Series(100 + 5 * np.sin(np.arange(len(idx)) / 9 + i), index=idx) for i, t in enumerate(tickers)}

    monkeypatch.setattr(data, "fetch_closes", closes)
    monkeypatch.setattr(data, "fetch_fed_path", lambda day, months_ahead=12: ("Dec 2027", closes(["ZQ"])["ZQ"] / 25))
    monkeypatch.setattr(news, "fetch_recent_macro_news", lambda **k: [])
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "EXPORTS_DIR", tmp_path / "exports")
    monkeypatch.delenv("WATCHLIST", raising=False)
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    return tmp_path


def test_gather_offline(offline):
    brief = send_brief.gather("5y", with_pdf=False)
    text = send_brief.render_text(brief)
    assert text.startswith("MACRO BRIEF") and "(percentile vs. last 10 years)" in text
    for name in ("Initial jobless claims", "US dollar index (DXY)", "Oil (WTI futures)", "Gold", "Bitcoin",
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
