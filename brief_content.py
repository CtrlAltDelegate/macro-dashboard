"""
Content of the emailed Macro Brief: which readings moved since the last edition, the plain-English fallback lead,
the watchlist, and the record of what each edition reported.

send_brief.py fetches the data and renders; this module decides what counts as news.
"""
from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

import config
from models import SCORE_BASIS, Signal, SignalChange, signal_changes
from models.signals import compute_delta, format_delta, typical_move

BRIEF_DAYS = (0, 2, 4)  # Mon, Wed, Fri
SCORE_LABEL = "Market Risk Level"
FED_PATH_LABEL = "Fed funds priced for"  # + " Dec 2027"

# Released monthly or quarterly: mentioned only when a new number has landed
MONTHLY = {"CPI YoY", "Unemployment", "Sahm Rule", "Building Permits", "Lending Standards"}
# In the dashboard but not the brief: each overlaps a reading the brief keeps (10Y-2Y, DXY, high-yield spread)
NOT_IN_BRIEF = {"10Y – 3M", "Broad Dollar", "IG OAS"}
# Weekly series whose date matters: a reading can be about a week old when the brief goes out
WEEK_ENDING = {"NFCI", "Net Liquidity", "Jobless Claims"}
MINOR_Z = 0.5  # below half of a typical move: listed, but visually quiet

# signal label: (name in the brief, one short gloss)
NAMES = {
    SCORE_LABEL: (f"Macro Risk ({SCORE_BASIS})", "combined risk score, higher = riskier"),
    "Net Liquidity": ("Net liquidity", "Fed balance sheet minus cash parked at the Treasury and Fed"),
    "10Y – 2Y": ("Yield curve (10Y-2Y)", "below zero has often preceded recessions"),
    "10Y Treasury": ("10Y Treasury yield", "benchmark for mortgages and long loans"),
    "10Y Real Yield": ("10Y real yield (TIPS)", "return after expected inflation; higher weighs on stocks and gold"),
    "10Y Breakeven": ("10Y expected inflation", "inflation rate the bond market is pricing"),
    "10Y Term Premium": ("10Y term premium", "extra yield for holding long bonds; can keep long rates high even when the Fed eases"),
    "30Y Mortgage": ("30Y mortgage rate", ""),
    "HY OAS": ("Junk bond spread (HY)", "extra yield on risky company debt; rising = stress"),
    "NFCI": ("Financial conditions (NFCI)", "above zero = tighter than average; published about 5 days late"),
    "Jobless Claims": ("Initial jobless claims", "weekly new unemployment filings; rising = weaker jobs"),
    "VIX": ("VIX", "expected stock market swings"),
    "Dollar Index (DXY)": ("US dollar index (DXY)", "dollar vs. six major currencies"),
    "Oil (WTI)": ("Oil (WTI futures)", ""),
    "Prime Rate": ("Prime rate", "base rate for most small-business loans"),
    "CPI YoY": ("CPI inflation, year over year", ""),
    "Sahm Rule": ("Sahm Rule", "recession signal at 0.50"),
    "Building Permits": ("Building permits", "early read on housing"),
    "Lending Standards": ("Bank lending standards", "net % of banks tightening; higher = harder to borrow"),
}


# ---------- edition dates and memory

def previous_brief_day(day: pd.Timestamp) -> pd.Timestamp:
    """Most recent Mon/Wed/Fri strictly before `day`."""
    d = day.normalize() - pd.Timedelta(days=1)
    while d.weekday() not in BRIEF_DAYS:
        d -= pd.Timedelta(days=1)
    return d


def edition_date(now: pd.Timestamp | None = None, *, scheduled: bool = False) -> pd.Timestamp:
    """Date the brief carries, in Eastern time. GitHub can start a scheduled run many hours late, even after
    midnight, so scheduled runs keep the date of the Mon/Wed/Fri they belong to."""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    day = now.tz_convert(ZoneInfo("America/New_York")).tz_localize(None).normalize()
    return previous_brief_day(day) if scheduled and day.weekday() not in BRIEF_DAYS else day


def state_path() -> Path:
    return config.CACHE_DIR / "brief_state.json"


def load_last_edition(day: pd.Timestamp) -> dict | None:
    """{"date", "readings"} of the latest edition before `day`, or None (first run, or the cache expired)."""
    try:
        editions = json.loads(state_path().read_text(encoding="utf-8"))["editions"]
        earlier = [e for e in editions if pd.Timestamp(e["date"]) < day and isinstance(e["readings"], dict)]
        return max(earlier, key=lambda e: e["date"]) if earlier else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_edition(day: str, signals: list[Signal], keep: int = 6) -> None:
    """Remember what this edition reported. Macro readings only: the watchlist is private and never stored."""
    try:
        editions = json.loads(state_path().read_text(encoding="utf-8"))["editions"]
        editions = [e for e in editions if e["date"] != day]
    except (OSError, ValueError, KeyError, TypeError):
        editions = []
    readings = {s.label: {"as_of": s.series.index[-1].date().isoformat(), "value": float(s.series.iloc[-1])}
                for s in signals}
    editions = sorted(editions + [{"date": day, "readings": readings}], key=lambda e: e["date"])[-keep:]
    state_path().parent.mkdir(parents=True, exist_ok=True)
    state_path().write_text(json.dumps({"editions": editions}, indent=1), encoding="utf-8")


# ---------- readings

def _size(z: float | None) -> str | None:
    if z is None:
        return None
    return "large" if abs(z) >= 2 else "notable" if abs(z) >= 1 else "normal" if abs(z) >= MINOR_Z else "small"


def _week_change(sig: Signal) -> str:
    s = sig.series
    then = s.asof(s.index[-1] - pd.Timedelta(days=7))
    if pd.isna(then) or (sig.unit == "pct" and then == 0):
        return "-"
    return format_delta(compute_delta(float(s.iloc[-1]), float(then), sig.unit), sig.unit)


def _name(label: str, as_of: pd.Timestamp) -> str:
    name = NAMES.get(label, (label, ""))[0]
    return f"{name}, week ended {as_of:%b} {as_of.day}" if label in WEEK_ENDING else name


def _item(sig: Signal, change: SignalChange | None) -> dict:
    s = sig.series
    item = {"signal": _name(sig.label, s.index[-1]), "now": sig.fmt.format(s.iloc[-1]),
            "gloss": NAMES.get(sig.label, ("", ""))[1], "as_of": s.index[-1].date().isoformat()}
    if sig.label not in MONTHLY:
        item["week"] = _week_change(sig)
    if change is not None:
        item["change"] = change.delta_text
        if _size(change.zscore):
            item["size_vs_typical"] = _size(change.zscore)
        if change.worse is not None:
            item["direction"] = "riskier" if change.worse else "safer"
    return item


def split_readings(signals: list[Signal], since: pd.Timestamp, seen: dict | None) -> dict[str, list[dict]]:
    """{"moved": new data and a different value, largest first; "unchanged": the rest;
    "background": monthly numbers with nothing new, which are context for the AI and not printed}."""
    signals = [s for s in signals if s.label not in NOT_IN_BRIEF]
    by_label = {s.label: s for s in signals}
    changes = signal_changes(signals, since, seen)
    released = {c.label for c in changes}
    # A monthly release is news even when the number repeats
    moved = [_item(by_label[c.label], c) for c in changes if c.delta != 0 or c.label in MONTHLY]
    shown = {c.label for c in changes if c.delta != 0} | (released & MONTHLY)
    rest = [s for s in signals if s.label not in shown]
    return {"moved": moved,
            "unchanged": [_item(s, None) for s in rest if s.label not in MONTHLY],
            "background": [_item(s, None) for s in rest if s.label in MONTHLY]}


# ---------- watchlist

def watchlist_items(prices: dict[str, pd.Series], names: dict[str, str], since: pd.Timestamp) -> list[dict]:
    """Price moves for the tracked tickers, most unusual week first. "relevant" = a bigger move than that ticker's
    typical one, either since the last edition or over the past week."""
    out = []
    for ticker, name in names.items():
        s = prices.get(ticker)
        if s is None or s.dropna().empty:
            out.append({"signal": name, "now": "unavailable", "relevant": False, "rank": -1.0})
            continue
        s = s.dropna()
        sig = Signal(name, s, "pct", None, "${:,.0f}" if s.iloc[-1] >= 1000 else "${:,.2f}", 1)
        change = next(iter(signal_changes([sig], since)), None)
        week, then = pd.Timedelta(days=7), s.asof(s.index[-1] - pd.Timedelta(days=7))
        typical = typical_move(s, week, "pct")
        week_z = abs(compute_delta(float(s.iloc[-1]), float(then), "pct") / typical) if typical and then else 0.0
        rank = max(week_z, abs(change.zscore) if change and change.zscore is not None else 0.0)
        out.append({"signal": name, "now": sig.fmt.format(s.iloc[-1]),
                    "change": change.delta_text if change else "no new price",
                    "week": _week_change(sig), "relevant": rank >= 1, "rank": rank})
    return sorted(out, key=lambda i: -i["rank"])


# ---------- lines computed from the data (no AI)

def rate_outlook(path: tuple[str, float] | None, fed_now: float | None) -> str:
    if not path or fed_now is None:
        return ""
    gap = path[1] - fed_now
    view = "about where it is now" if abs(gap) < 0.125 else \
        f"about {abs(gap):.2f} points {'higher, so markets expect hikes' if gap > 0 else 'lower, so markets expect cuts'}"
    return f"Futures price the Fed funds rate at {path[1]:.2f}% in {path[0]} vs. {fed_now:.2f}% today: {view}."


def borrowing_line(prime: float | None) -> str:
    """Prime and what it means for SBA 7(a) loans. The 3-point cap over $350,000 is 13 CFR 120.214."""
    if prime is None:
        return ""
    return (f"Prime rate is {prime:.2f}%. Variable-rate SBA 7(a) loans over $350,000 can charge at most prime plus "
            f"3 points, so up to {prime + 3:.2f}% today, and the rate moves when prime does.")


def fallback_lead(moved: list[dict], unchanged: list[dict], score: float | None, zone: str | None) -> dict[str, str]:
    """Interpretation built by rule, for when the AI is unavailable."""
    big = [m for m in moved if m.get("size_vs_typical") in ("large", "notable")]
    top = (big or moved)[:4]
    lead = {"what_changed": "; ".join(f"{m['signal']} is at {m['now']} ({m['change']})" for m in top) + "."}
    worse = sum(m.get("direction") == "riskier" for m in big)
    better = sum(m.get("direction") == "safer" for m in big)
    if not big:
        meaning = "Nothing moved more than it normally does, so the overall picture is the same."
    elif worse > better:
        meaning = f"The unusual moves lean toward more risk ({worse} riskier, {better} safer)."
    elif better > worse:
        meaning = f"The unusual moves lean toward less risk ({better} safer, {worse} riskier)."
    else:
        meaning = "The unusual moves do not clearly raise or lower risk."
    if score is not None:
        meaning += f" Overall risk is {score:.0f}/100 ({SCORE_BASIS}), in the {zone} zone."
    lead["what_it_means"] = meaning
    quiet = [m["signal"] for m in moved if m.get("size_vs_typical") == "small"] + [u["signal"] for u in unchanged]
    if quiet:
        lead["what_did_not_change"] = "Little or no change in " + "; ".join(quiet[:6]) + "."
    return lead
