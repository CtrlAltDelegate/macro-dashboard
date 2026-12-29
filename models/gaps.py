"""Where the Fed model and Kalshi's prices differ by more than the cost of trading. For tracking only: nothing here trades."""
from __future__ import annotations

import pandas as pd

import config

from .fed_odds import OUTCOMES, midpoint


def fee(price: float) -> float:
    """Kalshi's fee per contract, in dollars."""
    return config.KALSHI_FEE_RATE * price * (1 - price)


def edges(model: float, bid: float, ask: float) -> dict[str, float]:
    """The gain per contract the blended odds would imply, after the spread and fee, from buying yes or no."""
    blend = config.GAP_MODEL_WEIGHT * model + (1 - config.GAP_MODEL_WEIGHT) * (bid + ask) / 2
    no_ask = 1 - bid
    return {"blend": blend, "yes": blend - ask - fee(ask), "no": (1 - blend) - no_ask - fee(no_ask)}


def gap_table(model: dict[str, float], quotes: dict[str, tuple[float, float]], comparable: bool) -> pd.DataFrame:
    """One row per outcome with a usable quote: the better side, its edge, and whether to flag it. quotes: {outcome: (yes bid,
    yes ask)}. comparable: the market sources are usable and agree; without that nothing is flagged."""
    rows = []
    for outcome in OUTCOMES:
        bid, ask = quotes.get(outcome, (None, None))
        middle = midpoint(bid, ask)
        if middle is None:
            continue
        e = edges(model[outcome], bid, ask)
        side = max(("yes", "no"), key=e.get)
        rows.append({"outcome": outcome, "model": model[outcome], "market": middle, "blend": e["blend"], "side": side, "edge": e[side],
                     "flag": bool(comparable and round(e[side], 9) >= config.GAP_MIN_EDGE)})
    return pd.DataFrame(rows, columns=["outcome", "model", "market", "blend", "side", "edge", "flag"])
