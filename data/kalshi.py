"""
Public Fed markets from Kalshi (read-only, no key or account).

Each market is mapped to a decision date and outcome from its settlement rule, not from its ticker or position in the
list. A rule we don't recognize raises an error instead of being guessed at.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd
import requests

from models.fed_odds import OUTCOMES

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
DECISION_SERIES, LADDER_SERIES = "KXFEDDECISION", "KXFED"
TIMEOUT = 20
MAX_PAGES = 20

_DATE = r"(?P<date>[A-Z][a-z]+ \d{1,2}, \d{4})"
# "If the Federal Reserve does a Hike of 25bps on January 27, 2027, then the market resolves to Yes."
_DECISION_RULE = re.compile(
    rf"If the Federal Reserve does a (?P<way>Hike|Cut) of (?P<size>0|25|more than 25|>25)bps on {_DATE}, "
    r"then the market resolves to Yes\.")
# "... upper bound of the target federal funds rate ... is greater than 4.25% following the Federal Reserve's ... meeting"
_LADDER_RULE = re.compile(
    r"If the upper bound of the target federal funds rate published on the Federal Reserve's official website is "
    rf"greater than (?P<level>\d+\.\d+)% following the Federal Reserve's {_DATE} meeting, then the market resolves to Yes\.")
_CUT_50, _CUT_25, _HOLD, _HIKE_25, _HIKE_50 = OUTCOMES
_OUTCOME = {
    ("Cut", "more than 25"): _CUT_50, ("Cut", ">25"): _CUT_50, ("Cut", "25"): _CUT_25,
    ("Hike", "0"): _HOLD,  # Kalshi words "no change" as a hike of 0bps
    ("Hike", "25"): _HIKE_25, ("Hike", "more than 25"): _HIKE_50, ("Hike", ">25"): _HIKE_50,
}


def event_key(day: pd.Timestamp) -> str:
    return f"FOMC-{day:%Y-%m-%d}"


def map_market(rule: str) -> tuple[pd.Timestamp, dict[str, Any]]:
    """(decision date, {"outcome": ...} or {"above": rate %}) from a market's settlement rule."""
    m = _DECISION_RULE.fullmatch(rule.strip())
    if m and (m["way"], m["size"]) in _OUTCOME:
        return pd.Timestamp(m["date"]), {"outcome": _OUTCOME[m["way"], m["size"]]}
    m = _LADDER_RULE.fullmatch(rule.strip())
    if m:
        return pd.Timestamp(m["date"]), {"above": float(m["level"])}
    raise ValueError(f"unrecognized settlement rule: {rule[:160]!r}")


def fetch_markets(series: str) -> list[dict[str, Any]]:
    """Every open market in a series."""
    out, cursor = [], ""
    for _ in range(MAX_PAGES):
        params = {"series_ticker": series, "status": "open", "limit": 200}
        if cursor:
            params["cursor"] = cursor
        response = requests.get(f"{BASE_URL}/markets", params=params, timeout=TIMEOUT)
        response.raise_for_status()
        page = response.json()
        out += page.get("markets") or []
        cursor = page.get("cursor") or ""
        if not cursor:
            return out
    raise RuntimeError(f"{series}: more than {MAX_PAGES} pages")


def _number(value: Any) -> float | None:
    return None if value in (None, "") else float(value)


def to_quote(market: dict[str, Any]) -> dict[str, Any]:
    """A market_quotes row: yes bid and ask in dollars, with its mapping kept in raw_json."""
    day, mapping = map_market(market["rules_primary"])
    no_bid = _number(market.get("no_bid_dollars"))
    raw = {**mapping, "rule": market["rules_primary"]}
    raw.update({k: market[k] for k in ("status", "close_time", "yes_bid_dollars", "yes_ask_dollars", "no_bid_dollars",
                                       "yes_bid_size_fp", "yes_ask_size_fp", "open_interest_fp", "volume_24h_fp") if k in market})
    return {
        "instrument": market["ticker"], "event_key": event_key(day),
        "bid": _number(market.get("yes_bid_dollars")),
        "ask": None if no_bid is None else round(1 - no_bid, 4),  # the order book holds bids only
        "last": _number(market.get("last_price_dollars")), "volume": _number(market.get("volume_fp")),
        "raw_json": json.dumps(raw),
    }
