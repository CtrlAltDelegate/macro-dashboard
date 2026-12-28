"""How good were the forecasts? Scores, calibration, and the test a model must pass to lose its "Unproven" label."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

from .fed_odds import OUTCOMES

MARKET = "Kalshi"  # what the gaps are measured against, so what the model has to beat
UNPROVEN = "Unproven: track only"


def brier(p, outcome: int) -> float:
    """Sum of squared misses across outcomes. Lower is better; 0 is perfect."""
    return float(((np.asarray(p, dtype=float) - np.eye(len(p))[outcome]) ** 2).sum())


def log_loss(p, outcome: int) -> float:
    """Lower is better. Odds are floored at 1%, so one confident miss can't swamp everything."""
    return float(-np.log(max(0.01, p[outcome])))


def skill(model: float, market: float) -> float:
    """Above 0 beats the market."""
    return 1 - model / market if market > 0 else np.nan


def score_forecasts(forecasts: pd.DataFrame, outcomes: dict[str, str]) -> pd.DataFrame:
    """One scored row per saved forecast whose decision has happened. Missed ones have nothing to score.
    forecasts: store.read_forecasts(). outcomes: {event_key: outcome}."""
    rows = []
    for f in forecasts.itertuples():
        if f.status != "ok" or outcomes.get(f.event_key) not in OUTCOMES:
            continue
        odds, actual = json.loads(f.probs_json), OUTCOMES.index(outcomes[f.event_key])
        p = [odds[o] for o in OUTCOMES]
        rows.append((f.event_key, int(f.horizon), f.model_name, *p, actual, brier(p, actual), log_loss(p, actual)))
    return pd.DataFrame(rows, columns=["event_key", "horizon", "method", *OUTCOMES, "outcome", "brier", "log_loss"])


def live_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Average scores by days ahead and source. `skill` compares with Kalshi on the meetings both forecast."""
    rows = []
    for (horizon, method), group in scored.groupby(["horizon", "method"], sort=False):
        pair = _paired(scored, method, horizon)
        rows.append({"horizon": horizon, "method": method, "brier": group["brier"].mean(), "log_loss": group["log_loss"].mean(),
                     "skill": np.nan if method == MARKET or pair.empty else skill(pair[method].mean(), pair[MARKET].mean()),
                     "meetings": len(group)})
    return pd.DataFrame(rows, columns=["horizon", "method", "brier", "log_loss", "skill", "meetings"])


def _paired(scored: pd.DataFrame, method: str, horizon: int) -> pd.DataFrame:
    """Brier scores of `method` and the market, for the meetings that have both."""
    at = scored[scored["horizon"] == horizon].pivot(index="event_key", columns="method", values="brier")
    return at.reindex(columns=list(dict.fromkeys([method, MARKET]))).dropna()


def calibration(odds: np.ndarray, outcomes: np.ndarray) -> pd.DataFrame:
    """When it said X%, how often did it happen? Pools all five outcomes. odds: forecasts x outcomes."""
    p, hit = np.asarray(odds, dtype=float).reshape(-1, 5), np.eye(5)[np.asarray(outcomes, dtype=int)].reshape(-1, 5)
    group = np.minimum((p * 5 + 1e-9).astype(int), 4)
    return pd.DataFrame([{"range": f"{20 * b} to {20 * b + 20}%", "said": 100 * p[group == b].mean(), "happened": 100 * hit[group == b].mean(),
                          "count": int((group == b).sum())} for b in range(5) if (group == b).any()],
                        columns=["range", "said", "happened", "count"])


@dataclass(frozen=True)
class Gate:
    meetings: int
    low: float      # 90% interval for (market score - model score)
    high: float

    @property
    def passed(self) -> bool:
        return self.meetings >= config.GATE_MEETINGS and self.low > 0


def gate(scored: pd.DataFrame, model: str = "Model") -> Gate:
    """Live forecasts only, 7 days ahead, on meetings where both the model and Kalshi were saved."""
    pair = _paired(scored, model, config.GATE_HORIZON)
    better = (pair[MARKET] - pair[model]).to_numpy()
    if len(better) < 2:
        return Gate(len(better), np.nan, np.nan)
    draws = np.random.default_rng(config.GATE_SEED).choice(better, (config.GATE_DRAWS, len(better))).mean(axis=1)
    return Gate(len(better), *map(float, np.percentile(draws, (5, 95))))
