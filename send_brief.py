"""
Email the Macro Brief (Mon/Wed/Fri via .github/workflows/brief.yml, or run by hand).

The email body carries the full brief as text (so an email-reading agent can use it without opening
attachments); the PDF with charts is attached as a backup for humans. Subject is always
"[Macro Brief] YYYY-MM-DD ..." so it is easy to filter on.

Env (or .env): FRED_API_KEY, CLAUDE_API_KEY (optional: no AI section without it),
SMTP_USER, SMTP_PASSWORD (Gmail App Password), BRIEF_TO; optional WATCHLIST
(private tickers, see config.py), SMTP_HOST (smtp.gmail.com), SMTP_PORT (465), BRIEF_FROM (defaults to SMTP_USER).

    python send_brief.py             # build and send
    python send_brief.py --dry-run   # build, write exports/brief/<date>.eml + .html, don't send
    python send_brief.py --scheduled # send the current Mon/Wed/Fri edition unless it already went out
"""
from __future__ import annotations

import argparse
import html
import os
import re
import smtplib
import ssl
import sys
from datetime import date
from email.message import EmailMessage
from typing import Any

from dotenv import load_dotenv
load_dotenv()

import pandas as pd

import config
from data import fred_data
from brief_content import (FED_PATH_LABEL, already_sent, borrowing_line, build_watchlist, edition_date, fallback_lead, is_fund,
                           last_decision_line, load_last_edition, missing_line, missing_readings, previous_brief_day, projection_lines, rate_outlook, save_edition, split_readings,
                           watchlist_quiet_line)
from models import (SCORE_BASIS, SCORE_YEARS, Signal, collect_signals, compute_risk_model, compute_risk_thermostat,
                    risk_zone, warmup_start, yoy_fetch_start)
from models.macro_risk import PILLARS
from models.market_areas import AVERAGE_STOCK, INDEX, areas_text, find_areas, last_close

SUBJECT_TAG = "[Macro Brief]"
SCORE_NOTE = (f"Macro Risk ranks today's combined risk reading against the last {SCORE_YEARS} years (0 = lowest "
              f"risk in that time, 100 = highest). It blends growth, jobs, inflation, financial conditions, Fed "
              f"liquidity and corporate credit, so it moves slowly and is a relative rank, not a forecast.")
FOOTER = ("Full brief with charts attached as PDF. Data: FRED, Yahoo Finance. "
          "This is a read on the market, not financial advice.")

LEAD_SECTIONS = (
    ("what_changed", "What changed since {since}"),
    ("what_it_means", "What it means"),
    ("what_did_not_change", "What did not change"),
    ("what_to_watch", "What to watch"),
    ("drivers_paragraph", "Headlines in context"),
    ("asset_implications", "Asset implications (not financial advice)"),
)


def _last(s: pd.Series | None) -> float | None:
    if s is None:
        return None
    s = s.dropna()
    return float(s.iloc[-1]) if not s.empty else None


def brief_signals(collected: list[Signal], extra: dict[str, pd.Series], markets: dict[str, pd.Series],
                  fed_path: tuple[str, pd.Series]) -> list[Signal]:
    """The dashboard's signals plus the ones only the brief carries."""
    oil = markets.get("CL=F")
    if oil is None:
        oil = extra.get("DCOILWTICO")
    more = [
        ("10Y Real Yield", extra.get("DFII10"), "%", True, "{:.2f}%"),
        (f"{FED_PATH_LABEL} {fed_path[0]}", fed_path[1], "%", None, "{:.2f}%"),
        ("Prime Rate", extra.get("DPRIME"), "%", True, "{:.2f}%"),
        (config.BRIEF_MARKETS["DX-Y.NYB"], markets.get("DX-Y.NYB"), "pct", None, "{:.1f}"),
        (config.BRIEF_MARKETS["CL=F"], oil, "pct", None, "${:.2f}"),
        (config.BRIEF_MARKETS["GC=F"], markets.get("GC=F"), "pct", None, "${:,.0f}"),
    ]
    return collected + [Signal(label, s.dropna(), unit, worse, fmt, 1) for label, s, unit, worse, fmt in more
                        if s is not None and not s.dropna().empty]


def score_snapshot(risk_full: pd.DataFrame, composite: pd.Series, thermo: pd.Series) -> dict[str, Any]:
    """Headline score with its basis, plus the 12-month percentile for comparison and any missing input."""
    score = _last(thermo)
    if score is None:
        return {"rows": []}
    snap: dict[str, Any] = {"score": score, "zone": risk_zone(score)}
    snap["rows"] = [("Macro Risk", f"{score:.0f}/100 ({SCORE_BASIS}): {snap['zone']}")]
    year = _last(compute_risk_thermostat(composite, pd.Timedelta(days=365)))
    if year is not None:
        snap["rows"].append(("Same score, short view", f"{year:.0f}/100 (percentile vs. last 12 months)"))
    missing = [p for p in PILLARS if p not in risk_full.columns or risk_full[p].dropna().empty]
    if missing:
        snap["rows"].append(("Score caution", "computed without: " + ", ".join(
            p.replace("_", " ").lower() for p in missing)))
    return snap


def gather(lookback: str = "5y", *, with_pdf: bool = True, day: pd.Timestamp | None = None) -> dict[str, Any]:
    """Fetch data, work out what is new since the last edition, interpret it and (optionally) build the PDF."""
    from data import (fetch_valuation_data, fetch_macro_risk_data, fetch_yield_curve_data,
                      fetch_liquidity_data, fetch_model_input_series, fetch_recession_periods,
                      fetch_rotation_ladder_data, fetch_brief_series, fetch_closes, fetch_fed_path,
                      fetch_profiles, fetch_fed_projections)
    from ai_summary import generate_brief_interpretation

    if not config.FRED_API_KEY:
        raise RuntimeError("FRED_API_KEY not set")
    day = day if day is not None else edition_date()
    obs_start = config.lookback_to_observation_start(lookback)
    year_before = yoy_fetch_start(obs_start)
    val_full = fetch_valuation_data(observation_start=year_before)
    risk_full = fetch_macro_risk_data(observation_start=warmup_start(obs_start))
    yield_df = fetch_yield_curve_data(observation_start=obs_start)
    liquidity_full = fetch_liquidity_data(observation_start=year_before)
    model_inputs = fetch_model_input_series(observation_start=year_before) or {}
    extra = fetch_brief_series(observation_start=year_before)
    prices_from = (day - pd.DateOffset(years=2)).date().isoformat()
    markets = fetch_closes(list(config.BRIEF_MARKETS), prices_from)
    fed_path = fetch_fed_path(day)
    areas = find_areas(fetch_closes([INDEX, AVERAGE_STOCK, *config.MARKET_AREAS], (day - pd.DateOffset(years=11)).date().isoformat()),
                       last_close(pd.Timestamp.now(tz="UTC")), day)
    projections = fetch_fed_projections()
    names = config.watchlist()
    prices = fetch_closes(list(names), prices_from, private=True)
    profiles = fetch_profiles(list(names))
    kinds = {t: p.get("type", "") for t, p in profiles.items()}

    if all(df.empty for df in (val_full, risk_full, yield_df, liquidity_full)):
        raise RuntimeError("no FRED data could be loaded")  # no email beats an empty one; the backup run tries again

    start = pd.Timestamp(obs_start) if obs_start else None
    risk_df = risk_full[risk_full.index >= start] if start is not None else risk_full
    val_df = val_full[val_full.index >= start] if start is not None else val_full
    composite, thermo = compute_risk_model(risk_full, obs_start)
    snap = score_snapshot(risk_full, composite, thermo)

    last = load_last_edition(day)
    since = pd.Timestamp(last["date"]) if last else previous_brief_day(day)
    signals = brief_signals(
        collect_signals(val_df=val_df, risk_full=risk_full, yield_df=yield_df, liquidity_full=liquidity_full,
                        model_inputs=model_inputs, thermo=thermo),
        extra, markets, fed_path)
    missing = missing_readings(signals)
    target = [extra.get(sid, pd.Series(dtype=float)) for sid in ("DFEDTARL", "DFEDTARU")]
    decided = last_decision_line(*target, day)
    expected = projection_lines(projections, extra.get("FEDTARMDLR", pd.Series(dtype=float)), *target, day)
    missing += [name for name, loaded in (("Strengths and weaknesses", areas), ("Fed's latest decision", decided),
                                          ("Fed officials' projections", expected)) if not loaded]
    strengths, fed_plans = areas_text(areas) if areas else "", "\n".join(x for x in (decided, *expected) if x)
    readings = split_readings(signals, since, last["readings"] if last else None)
    watch = build_watchlist(prices, names, since, kinds)
    path_now = _last(fed_path[1])
    outlook = rate_outlook((fed_path[0], path_now) if path_now is not None else None, _last(extra.get("DFF")))

    try:
        from news import brief_filter, fetch_recent_macro_news, rank_macro_relevance
        sectors = {"Crypto" if kinds.get(t) == "CRYPTOCURRENCY" or t.endswith("-USD") else
                   profiles.get(t, {}).get("sector", "") for t in names}
        companies = {n for t, n in names.items() if not is_fund(n, kinds.get(t, ""))}
        headlines = rank_macro_relevance(
            fetch_recent_macro_news(max_articles=12, max_age_days=7, keep=brief_filter(sectors, companies)),
            max_return=5)
    except Exception as e:
        print(f"Headlines unavailable: {e}", file=sys.stderr)
        headlines = []

    ai, ai_error, lead = None, None, {}
    if readings["moved"]:  # with nothing new there is nothing to interpret: the brief says so in one line
        ai = generate_brief_interpretation({
            "since": f"{since:%Y-%m-%d}",
            "macro_risk": dict(snap["rows"]), "how_to_read_macro_risk": SCORE_NOTE,
            "moved": readings["moved"], "new_reading_same_value": readings["same"],
            "no_new_data": [{"signal": r["signal"], "last_reading": f"{r['now']}, dated {r['as_of']}"}
                            for r in readings["stale"] + readings["background"]],
            "could_not_load": missing,
            "strengths_and_weaknesses": strengths, "fed_plans": fed_plans,
            "rate_outlook": outlook, "watchlist": {k: watch[k] for k in ("flagged", "funds", "also")},
        }, headlines, day.date().isoformat())
        ai_error = ai.get("_error") if ai else None
        if ai_error:
            print(f"AI interpretation failed: {ai_error}", file=sys.stderr)
        lead = ai if ai and not ai_error else fallback_lead(
            readings["moved"], readings["same"], snap.get("score"), snap.get("zone"))

    brief = {
        "date": day.date().isoformat(),
        "since": since,
        "snapshot": snap,
        "moved": readings["moved"],
        "same": readings["same"],
        "stale": readings["stale"],
        "missing": missing,
        "watchlist": watch,
        "strengths": strengths,
        "fed_plans": fed_plans,
        "rates": " ".join(x for x in (outlook, borrowing_line(_last(extra.get("DPRIME")))) if x),
        "headlines": headlines,
        "lead": lead,
        "lead_is_ai": bool(ai and not ai_error),
        "signals": signals,
        "pdf": None,
    }
    if with_pdf:
        try:
            brief["pdf"] = _build_pdf(brief, lookback, val_full, risk_full, risk_df, yield_df, liquidity_full,
                                      composite, thermo, model_inputs, obs_start, fetch_rotation_ladder_data,
                                      fetch_recession_periods)
        except Exception as e:  # the email still goes out without the attachment
            print(f"PDF build failed: {e}", file=sys.stderr)
    return brief


def _build_pdf(brief, lookback, val_full, risk_full, risk_df, yield_df, liquidity_full, composite, thermo,
               model_inputs, obs_start, fetch_ladder, fetch_recessions) -> bytes:
    from charts.build import build_all_charts, add_recession_shading, build_macro_radar_chart
    from pdf_report import build_dashboard_pdf
    from plotly_export import export_plotly_to_png_or_error
    from refresh import EXPORT_NAMES

    try:
        ladder_df = fetch_ladder(start=obs_start)
    except Exception:
        ladder_df = pd.DataFrame()
    figs = build_all_charts(val_full, risk_df, yield_df, liquidity_full, ladder_df, show_event_markers=False,
                            composite=composite, thermo=thermo, display_start=obs_start,
                            ig_series=None)  # the brief tracks only the high-yield spread
    try:
        recessions = fetch_recessions(observation_start=obs_start)
        for fig in figs:
            add_recession_shading(fig, recessions)
    except Exception:
        pass

    # The brief keeps one curve spread
    curve = figs[EXPORT_NAMES.index("04_yield_curve_10y_3m.png")]
    if curve is not None:
        curve.data = [t for t in curve.data if t.name == "10Y – 2Y"]
        curve.update_layout(title_text="Yield Curve (10Y – 2Y)")
    titles = {"04_yield_curve_10y_3m.png": "Yield Curve 10Y 2Y",
              "07_market_risk_level.png": f"Market Risk Level ({SCORE_BASIS})"}

    skip = {"02_stock_market_pressure.png", "08_rotation_ladder.png"}  # dashboard only
    summary = {
        "type": "summary",
        "report_date": brief["date"],
        "lookback_label": lookback,
        "lead": lead_sections(brief),
        "snapshot": {"extra": brief["snapshot"]["rows"]},
        "radar_fig": build_macro_radar_chart(risk_df, liquidity_full, yield_df, thermo),
        "macro_drivers": [{**a, "summary": ""} for a in linked_headlines(brief)],
        "changes_since": f"{brief['since']:%a %b} {brief['since'].day}",
        "changes": brief["moved"],
        "unchanged": unchanged_line(brief),
    }
    charts = [
        {"type": "chart", "title": titles.get(name, name[3:-4].replace("_", " ").title()), "fig": fig}
        for fig, name in zip(figs, EXPORT_NAMES) if fig is not None and name not in skip
    ]
    export = lambda f: export_plotly_to_png_or_error(f, width=800, height=450)[0]  # noqa: E731
    return build_dashboard_pdf([summary] + charts, report_date=brief["date"], lookback_label=lookback,
                               export_fn=export)


# ---------- rendering

def subject(brief: dict) -> str:
    snap = brief["snapshot"]
    tail = (f" - Macro Risk {snap['score']:.0f}/100, {SCORE_BASIS} ({snap['zone']})"
            if snap.get("score") is not None else "")
    return f"{SUBJECT_TAG} {brief['date']}{tail}"


def _since_text(brief: dict) -> str:
    s = brief["since"]
    return f"{s:%a %b} {s.day}"


def lead_sections(brief: dict) -> list[tuple[str, str]]:
    """[(title, text)] shown before any table."""
    if not brief["moved"]:
        out = [("Nothing new", f"No tracked reading has moved since the last edition ({_since_text(brief)}).")]
    else:
        out = [(title.format(since=_since_text(brief)), brief["lead"][key].strip())
               for key, title in LEAD_SECTIONS if brief["lead"].get(key)]
        if not brief["lead_is_ai"]:
            out.append(("Note", "The AI interpretation was unavailable, so the lines above are rule-based."))
    for title, key in (("Strengths and weaknesses", "strengths"), ("What the Fed plans", "fed_plans")):
        if brief.get(key):
            out.append((title, brief[key]))
    if brief["rates"]:
        out.append(("Rates and borrowing", brief["rates"]))
    if brief.get("missing"):
        out.append(("Missing data", missing_line(brief["missing"])))
    return out


def unchanged_line(brief: dict) -> str:
    """Everything that did not move, in one line, with old readings dated. Skipped when nothing moved: the lead
    already says so."""
    if not brief["moved"]:
        return ""
    parts = []
    if brief["same"]:
        parts.append("New reading, same value: " + "; ".join(f"{u['signal']}: {u['now']}" for u in brief["same"]) + ".")
    if brief["stale"]:
        def dated(u: dict) -> str:
            day = pd.Timestamp(u["as_of"])
            return f"{u['signal']}: {u['now']}" + ("" if "week ended" in u["signal"] else f" ({day:%b} {day.day})")
        parts.append("No new data since the last edition: " + "; ".join(dated(u) for u in brief["stale"]) + ".")
    return " ".join(parts)


def linked_headlines(brief: dict) -> list[dict]:
    """The headlines the interpretation used; without AI, the top three. Shown as links only."""
    if not brief["lead_is_ai"]:
        return brief["headlines"][:3]
    used = {int(n) for n in re.findall(r"\d+", brief["lead"].get("headlines_used", ""))}
    return [a for i, a in enumerate(brief["headlines"], 1) if i in used]


def render_text(brief: dict) -> str:
    out = [f"MACRO BRIEF - {brief['date']}", ""]
    out += [f"{k}: {v}" for k, v in brief["snapshot"]["rows"][:1]] + [""]
    for title, text in lead_sections(brief):
        out += [title.upper(), text, ""]
    watch, quiet_line = brief["watchlist"], watchlist_quiet_line(brief["watchlist"])
    if watch["flagged"] or watch["funds"] or quiet_line:
        out.append("WATCHLIST")
        out += [f"- {w['signal']}: {w['now']} ({w['change']} since {_since_text(brief)}; {w['week']} on the week) "
                f"- {w['why']}" for w in watch["flagged"]]
        out += [f"- {line}" for line in (watch["funds"], quiet_line) if line] + [""]
    if brief["moved"]:
        out.append(f"WHAT MOVED SINCE {_since_text(brief).upper()}")
        for m in brief["moved"]:
            extra = "; ".join(x for x in (f"week {m['week']}" if m.get("week") else "",
                                          f"{m['size_vs_typical']} move" if m.get("size_vs_typical") else "",
                                          m.get("direction"), m["gloss"]) if x)
            out.append(f"- {m['signal']}: {m['now']} ({m['change']}{'; ' + extra if extra else ''})")
        if unchanged_line(brief):
            out.append(unchanged_line(brief))
        out.append("")
    if brief["snapshot"]["rows"]:
        out.append("ABOUT THE SCORE")
        out += [f"- {k}: {v}" for k, v in brief["snapshot"]["rows"][1:]] + [f"- {SCORE_NOTE}", ""]
    if linked_headlines(brief):
        out.append("HEADLINE LINKS")
        out += [f"- {a.get('title', '')} ({a.get('source', '')}): {a.get('link', '')}" for a in linked_headlines(brief)]
        out.append("")
    out.append(FOOTER)
    return "\n".join(out)


def render_html(brief: dict) -> str:
    e = html.escape
    quiet = "color:#888;font-size:13px"

    def table(head: list[str], rows: list[tuple[list[str], bool, bool]]) -> str:
        """rows: (cells, bold, grey)"""
        cells = "".join(f"<th align='left'>{e(h)}</th>" for h in head)
        body = "".join(
            f"<tr style='{'color:#888' if grey else 'font-weight:bold' if bold else ''}'>"
            + "".join(f"<td>{e(c)}</td>" for c in row) + "</tr>" for row, bold, grey in rows)
        return f"<table cellpadding='3'><tr>{cells}</tr>{body}</table>"

    parts = [f"<h2>Macro Brief - {e(brief['date'])}</h2>"]
    parts += [f"<p><b>{e(k)}:</b> {e(v)}</p>" for k, v in brief["snapshot"]["rows"][:1]]
    for title, text in lead_sections(brief):
        parts += [f"<h3>{e(title)}</h3>", "<p>" + "<br>".join(e(x) for x in text.splitlines()) + "</p>"]
    watch, quiet_line = brief["watchlist"], watchlist_quiet_line(brief["watchlist"])
    if watch["flagged"] or watch["funds"] or quiet_line:
        parts.append("<h3>Watchlist</h3>")
        if watch["flagged"]:
            parts.append(table(["Bigger moves", "Now", "Since last edition", "Past week", "Why"],
                               [([w["signal"], w["now"], w["change"], w["week"], w["why"]], False, False)
                                for w in watch["flagged"]]))
        if watch["funds"]:
            parts.append(f"<p>{e(watch['funds'])}</p>")
        if quiet_line:
            parts.append(f"<p style='{quiet}'>{e(quiet_line)}</p>")
    if brief["moved"]:
        parts.append(f"<h3>What moved since {e(_since_text(brief))}</h3>")
        parts.append(table(["Reading", "Now", "Change", "Past week", "vs. typical", "Direction", "What it is"], [
            ([m["signal"], m["now"], m["change"], m.get("week", "-"), m.get("size_vs_typical", "-"),
              m.get("direction", "-"), m["gloss"]],
             m.get("size_vs_typical") in ("large", "notable"), m.get("size_vs_typical") == "small")
            for m in brief["moved"]]))
        if unchanged_line(brief):
            parts.append(f"<p style='{quiet}'>{e(unchanged_line(brief))}</p>")
    if brief["snapshot"]["rows"]:
        more = "".join(f"{e(k)}: {e(v)}<br>" for k, v in brief["snapshot"]["rows"][1:])
        parts.append(f"<h3>About the score</h3><p style='color:#555;font-size:13px'>{more}{e(SCORE_NOTE)}</p>")
    if linked_headlines(brief):
        items = "".join(f"<li><a href='{e(a.get('link', ''))}'>{e(a.get('title', ''))}</a> ({e(a.get('source', ''))})"
                        "</li>" for a in linked_headlines(brief))
        parts += ["<h3>Headline links</h3>", f"<ul>{items}</ul>"]
    parts.append(f"<p style='color:#888'>{e(FOOTER)}</p>")
    return "<html><body style='font-family:Arial,sans-serif;font-size:14px'>" + "".join(parts) + "</body></html>"


def build_message(brief: dict, sender: str, to: str) -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject(brief)
    msg["From"] = sender
    msg["To"] = to
    msg.set_content(render_text(brief))
    msg.add_alternative(render_html(brief), subtype="html")
    if brief.get("pdf"):
        msg.add_attachment(brief["pdf"], maintype="application", subtype="pdf",
                           filename=f"macro-brief-{brief['date']}.pdf")
    return msg


def send(msg: EmailMessage) -> None:
    host = os.getenv("SMTP_HOST", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "465"))
    user, password = os.getenv("SMTP_USER", ""), os.getenv("SMTP_PASSWORD", "")
    if not user or not password:
        raise RuntimeError("SMTP_USER / SMTP_PASSWORD not set")
    ctx = ssl.create_default_context()
    if port == 465:
        with smtplib.SMTP_SSL(host, port, context=ctx, timeout=60) as s:
            s.login(user, password)
            s.send_message(msg)
    else:
        with smtplib.SMTP(host, port, timeout=60) as s:
            s.starttls(context=ctx)
            s.login(user, password)
            s.send_message(msg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="write .eml/.html to exports/brief/ instead of sending")
    ap.add_argument("--scheduled", action="store_true",
                    help="send the current Mon/Wed/Fri edition, or do nothing if it already went out")
    ap.add_argument("--no-pdf", action="store_true", help="skip the PDF attachment (faster)")
    ap.add_argument("--to", default=os.getenv("BRIEF_TO", ""), help="recipient (default: BRIEF_TO)")
    ap.add_argument("--lookback", default="5y", choices=config.LOOKBACK_OPTIONS)
    args = ap.parse_args(argv)

    sender = os.getenv("BRIEF_FROM") or os.getenv("SMTP_USER", "")
    if not args.dry_run and not (args.to and sender):
        print("Set BRIEF_TO and SMTP_USER (or BRIEF_FROM).", file=sys.stderr)
        return 1
    day = edition_date(scheduled=args.scheduled)
    if args.scheduled and not args.dry_run and already_sent(day):
        print(f"The {day.date()} edition already went out; nothing to do.")
        return 0
    fred_data.RETRY_DELAYS = (2, 8)
    try:
        brief = gather(args.lookback, with_pdf=not args.no_pdf, day=day)
    except Exception as e:
        print(f"Brief failed: {e}", file=sys.stderr)
        return 1
    if args.dry_run:
        # Placeholder addresses: dry-run output is uploaded as a workflow artifact, which is public in a
        # public repo (secret masking covers logs, not artifacts).
        msg = build_message(brief, "sender@example.com", "recipient@example.com")
        out = config.EXPORTS_DIR / "brief"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{brief['date']}.eml").write_bytes(bytes(msg))
        (out / f"{brief['date']}.html").write_text(render_html(brief), encoding="utf-8")
        print(f"Dry run: wrote {out / brief['date']}.eml/.html  Subject: {msg['Subject']}")
        return 0
    msg = build_message(brief, sender, args.to)
    send(msg)
    print(f"Sent: {msg['Subject']}")
    try:  # what the next edition compares against
        save_edition(brief["date"], brief["signals"], brief["missing"])
    except OSError as e:
        print(f"Could not record this edition: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
