"""
Fed decision model: odds of a cut, hold or hike from the economy and stocks alone. Market pricing is left out on purpose, or
the model would copy the market and the gap between them would mean nothing. A second version that adds the 2-year yield
is a benchmark only.

Every forecast uses only what was published by the day before it was made. Pure functions, no fetching.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

from .fed_odds import OUTCOMES, STEP
from .macro_state import change, latest, monthly
from .scorecard import brier, log_loss

INPUTS = ("PCEPILFE", "UNRATE", "NROU", "FEDTARMDLR", "DGS2", config.STOCKS)
FEATURES = ("rule_gap", "inflation_momentum", "labor_momentum", "last_decision", "stock_move")
BENCHMARK_FEATURES = (*FEATURES, "two_year_gap")
MODEL, BENCHMARK = "Model", "Benchmark"
HOLD, REPEAT, FREQUENCY = "Always hold", "Repeat the last decision", "Long-run frequencies"
METHODS = (MODEL, BENCHMARK, HOLD, REPEAT, FREQUENCY)
VERSIONS = {MODEL: FEATURES, BENCHMARK: BENCHMARK_FEATURES}
DAY = pd.Timedelta(days=1)
_CLASS = np.array([0, 0, 1, 2, 2])  # outcome -> cut, hold, hike
_HOLD = OUTCOMES.index("hold")


def fingerprint(*inputs) -> str:
    """A short hash of whatever went into a forecast, to show later that nothing changed."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]


def outcome_index(before: float, after: float) -> int:
    """Position in OUTCOMES of a move between two target rates (upper bounds, %)."""
    return int(np.clip(round((after - before) / STEP), -2, 2)) + 2


# ---------- features

def taylor_rate(r_star: float, inflation: float, u_star: float, unemployment: float) -> float:
    return r_star + inflation + 0.5 * (inflation - 2) + 1.0 * (u_star - unemployment)


def _recent(dates: np.ndarray, values: np.ndarray, date: pd.Timestamp) -> tuple[np.datetime64, float] | None:
    """The last daily reading, or None if it's over 10 days old."""
    if not len(dates) or np.datetime64(date) - dates[-1] > np.timedelta64(10, "D"):
        return None
    return dates[-1], float(values[-1])


def features_as_of(source, decisions: pd.DataFrame, known: pd.Timestamp) -> dict[str, float]:
    """Every feature, plus the target's lower bound, from what was published by `known`. source: a PointInTime.
    decisions: data.fomc.decision_table(). A feature that can't be worked out is NaN."""
    core = monthly(*source.arrays("PCEPILFE", known), known)
    jobless = monthly(*source.arrays("UNRATE", known), known)
    inflation = latest(change(core, 12, pct=True))
    quarter = latest(change(core, 3, pct=True))
    dates, values = source.arrays("NROU", known)  # runs ten years ahead, so stop at today
    current = values[dates <= np.datetime64(known)]
    u_star = float(current[-1]) if len(current) else np.nan
    _, longer_run = source.arrays("FEDTARMDLR", known)
    r_star = float(longer_run[-1]) - 2 if len(longer_run) else 2.0

    past = decisions[decisions["decision_date"] <= known]
    if past.empty:  # the first decision in the calendar: nothing before it, so its own starting point
        lower, upper, last = *decisions.iloc[0][["target_lower_before", "target_upper_before"]], 0.0
    else:
        row = past.iloc[-1]
        lower, upper = row["target_lower_after"], row["target_upper_after"]
        last = float(np.sign(upper - row["target_upper_before"]))
    middle = (lower + upper) / 2

    dates, values = source.arrays(config.STOCKS, known)
    stock_move, now = np.nan, _recent(dates, values, known)
    if now is not None:
        i = int(np.searchsorted(dates, np.datetime64(pd.Timestamp(now[0]) - pd.DateOffset(months=3)), side="right")) - 1
        if i >= 0:
            stock_move = 100 * (now[1] / values[i] - 1)
    two_year = _recent(*source.arrays("DGS2", known), known)
    return {
        "rule_gap": taylor_rate(r_star, inflation, u_star, latest(jobless)) - middle,
        "inflation_momentum": 100 * ((1 + quarter / 100) ** 4 - 1) - 2,
        "labor_momentum": latest(change(jobless, 3)),
        "last_decision": last, "stock_move": stock_move,
        "two_year_gap": two_year[1] - middle if two_year else np.nan, "lower": float(lower),
    }


def build_sample(source, decisions: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """One row per scheduled decision so far: features as known the day before a forecast made `horizon` days ahead, and what
    happened, measured from the target in force the day before the decision."""
    rows, index = [], []
    for d in decisions[decisions["scheduled"]].itertuples():
        known = d.decision_date - (horizon + 1) * DAY
        before = decisions[decisions["decision_date"] <= known]
        rows.append({**features_as_of(source, decisions, known), "outcome": outcome_index(d.target_upper_before, d.target_upper_after),
                     "previous": outcome_index(before.iloc[-1]["target_upper_before"], before.iloc[-1]["target_upper_after"]) if len(before) else _HOLD,
                     "approximate": any(source.is_approximate(sid, known) for sid in INPUTS)})
        index.append(d.decision_date)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index))


# ---------- the regression

@dataclass(frozen=True)
class Fit:
    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray           # (features + 1) x 3; the first row is the intercept
    big_cut: float                # share of cuts, and of hikes, that were 50 bp or more
    big_hike: float


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _solve(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    """Multinomial logistic regression with a squared penalty, by Newton's method. x: intercept first. The intercepts get only a
    token penalty, so the average odds stay free."""
    n, k = x.shape
    ridge = np.full((k, 3), penalty)
    ridge[0] = 1e-3
    target, w = np.eye(3)[y], np.zeros((k, 3))

    def loss(w):
        return -np.log(np.maximum(_softmax(x @ w)[np.arange(n), y], 1e-300)).sum() + 0.5 * (ridge * w ** 2).sum()

    current = loss(w)
    for _ in range(100):
        p = _softmax(x @ w)
        gradient = x.T @ (p - target) + ridge * w
        if np.abs(gradient).max() < 1e-7:
            break
        curve = p[:, :, None] * np.eye(3) - p[:, :, None] * p[:, None, :]
        hessian = np.einsum("ni,nj,nab->iajb", x, x, curve).reshape(3 * k, 3 * k) + np.diag(ridge.ravel())
        step, size = np.linalg.solve(hessian, gradient.ravel()).reshape(k, 3), 1.0
        while size > 1e-6 and loss(w - size * step) > current:
            size /= 2
        w = w - size * step
        current = loss(w)
    return w


def fit(sample: pd.DataFrame, features: tuple[str, ...], penalty: float) -> Fit:
    """sample: rows with no missing features."""
    x, outcome = sample[list(features)].to_numpy(dtype=float), sample["outcome"].to_numpy()
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    weights = _solve(np.c_[np.ones(len(x)), (x - mean) / scale], _CLASS[outcome], penalty)
    count = np.bincount(outcome, minlength=5) + 1  # one added to each, so nothing is ruled out
    return Fit(tuple(features), mean, scale, weights, count[0] / (count[0] + count[1]), count[4] / (count[3] + count[4]))


def predict(model: Fit, row) -> np.ndarray:
    """Odds of each of OUTCOMES. row: features by name, plus `lower`, the target's lower bound."""
    x = (np.array([row[f] for f in model.features], dtype=float) - model.mean) / model.scale
    cut, hold, hike = _softmax((np.r_[1.0, x] @ model.weights)[None])[0]
    if row["lower"] <= 0:  # no room to cut
        cut = 0.0
    p = np.array([cut * model.big_cut, cut * (1 - model.big_cut), hold, hike * (1 - model.big_hike), hike * model.big_hike])
    return p / p.sum()


def _usable(sample: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    return sample.dropna(subset=list(features))


def _walk(sample: pd.DataFrame, features: tuple[str, ...], penalty: float, start: int) -> np.ndarray:
    """Odds for each row from `start` on, refitting on the rows before it."""
    return np.array([predict(fit(sample.iloc[:i], features, penalty), sample.iloc[i]) for i in range(start, len(sample))])


def choose_penalty(sample: pd.DataFrame, features: tuple[str, ...]) -> float:
    """The penalty that forecast best before the test period begins, so no test result can influence it."""
    early = _usable(sample[sample.index < config.FED_TEST_START], features)
    if len(early) <= config.FED_MIN_MEETINGS:
        return config.FED_PENALTIES[-1]
    actual = early["outcome"].to_numpy()[config.FED_MIN_MEETINGS:]
    score = {c: np.mean([log_loss(p, o) for p, o in zip(_walk(early, features, c, config.FED_MIN_MEETINGS), actual)])
             for c in config.FED_PENALTIES}
    return min(score, key=score.get)


# ---------- backtest and today's forecast

def backtest(sample: pd.DataFrame) -> pd.DataFrame:
    """One row per test meeting and method, with odds and scores. Every method is scored on the same meetings."""
    ready = _usable(sample, BENCHMARK_FEATURES)
    first = int((ready.index < config.FED_TEST_START).sum())
    columns = ["decision", "method", "approximate", *OUTCOMES, "outcome", "brier", "log_loss"]
    if first < config.FED_MIN_MEETINGS or first == len(ready):
        return pd.DataFrame(columns=columns)
    odds = {name: _walk(ready, features, choose_penalty(sample, features), first) for name, features in VERSIONS.items()}
    past = [np.bincount(sample.loc[sample.index < d, "outcome"], minlength=5) for d in ready.index[first:]]
    odds[HOLD] = np.tile(np.eye(5)[_HOLD], (len(ready) - first, 1))
    odds[REPEAT] = np.eye(5)[ready["previous"].to_numpy()[first:]]
    odds[FREQUENCY] = np.array([c / c.sum() for c in past])
    rows = []
    for i, (decision, row) in enumerate(ready.iloc[first:].iterrows()):
        for method in METHODS:
            p, o = odds[method][i], int(row["outcome"])
            rows.append((decision, method, bool(row["approximate"]), *p, o, brier(p, o), log_loss(p, o)))
    return pd.DataFrame(rows, columns=columns)


def backtest_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Average scores by kind of data and method, with the number of meetings."""
    groups = scores.groupby(["approximate", "method"], sort=False)
    out = groups[["brier", "log_loss"]].mean()
    out["meetings"] = groups.size()
    return out.reset_index()


def beats_baselines(scores: pd.DataFrame) -> bool:
    """True if the model's average Brier score beat all three simple rules, on approximate and as-published data alike."""
    average = scores.pivot_table(index="approximate", columns="method", values="brier")
    return bool(len(average)) and all((average[MODEL] < average[rule]).all() for rule in (HOLD, REPEAT, FREQUENCY))


def forecast(source, decisions: pd.DataFrame, decision: pd.Timestamp, day: pd.Timestamp) -> dict[str, dict]:
    """{version: {"odds": {outcome: 0-1}, "features": {...}, "input_hash": ...}} for one decision, made on `day`. The model is fitted to
    past forecasts made equally far ahead (30 days at most). A version with a missing input is left out."""
    horizon = int(np.clip((decision - day).days, 1, max(config.FORECAST_HORIZONS)))
    sample, now, out = build_sample(source, decisions, horizon), features_as_of(source, decisions, day - DAY), {}
    for name, features in VERSIONS.items():
        ready = _usable(sample, features)
        if len(ready) <= config.FED_MIN_MEETINGS or any(np.isnan(now[f]) for f in (*features, "lower")):
            continue
        penalty = choose_penalty(sample, features)
        used = {f: now[f] for f in (*features, "lower")}
        out[name] = {"odds": dict(zip(OUTCOMES, map(float, predict(fit(ready, features, penalty), now)))), "features": used,
                     "input_hash": fingerprint(ready[[*features, "outcome"]].to_csv(float_format="%.10g"), used, penalty, horizon)}
    return out
