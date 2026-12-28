"""
Stress tests: what positions would gain or lose in a scenario, and over a range of simulated quarters. Pure functions.

Shares and crypto move by their estimated sensitivities to seven market factors. Options are repriced with Black-Scholes,
because a straight-line estimate can show a loss bigger than the premium.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config

# factor: True = percent moves of a price, False = basis-point moves of a yield or spread held in percent
FACTORS = {"sp500": True, "us2y": False, "us10y": False, "baa_spread": False, "wti": True, "dollar": True, "bitcoin": True}
VIX = "vix"  # not a factor: only used to move option volatility
COLUMNS = (*FACTORS, VIX)
# Tickers that are a factor themselves
DIRECT = {"^GSPC": "sp500", "SPY": "sp500", "VOO": "sp500", "IVV": "sp500", "BTC-USD": "bitcoin"}


@dataclass(frozen=True)
class Position:
    label: str
    ticker: str
    kind: str                           # stock, etf, crypto, option or cash
    quantity: float                     # negative = short; dollars for cash
    multiplier: float = 1.0
    right: str | None = None            # call or put
    strike: float | None = None
    expiry: pd.Timestamp | None = None
    implied_vol: float | None = None    # 0.25 = 25%


@dataclass(frozen=True)
class Sensitivity:
    beta: np.ndarray                    # percent move per unit of each factor
    r2: float
    weeks: int
    direct: bool = False

    @property
    def weak(self) -> bool:
        return self.r2 < config.STRESS_WEAK_R2


# ---------- factor moves

def _move(now, before, percent: bool):
    return 100 * (now / before - 1) if percent else 100 * (now - before)


def weekly_moves(levels: pd.DataFrame) -> pd.DataFrame:
    """Friday-to-Friday moves of every factor and the VIX, for weeks where all have a price. levels: daily, in COLUMNS."""
    weekly = pd.DataFrame({c: _weekly_last(levels[c]) for c in COLUMNS})
    return pd.DataFrame({c: _move(weekly[c], weekly[c].shift(1), FACTORS.get(c, True)) for c in COLUMNS}).dropna()


def _weekly_last(s: pd.Series) -> pd.Series:
    """Last price of each finished week (to Friday); a week with none stays missing. Oil below zero has no percent move."""
    s = s.dropna()
    s = s[s > 0] if s.name != "baa_spread" else s
    if s.empty:
        return s
    out = s.resample("W-FRI").last()
    return out[out.index <= s.index[-1] + pd.Timedelta(days=1)]  # allows for a Friday holiday


def fill_missing(stated: dict[str, float], weekly: pd.DataFrame) -> pd.Series:
    """Every factor's move and the VIX's: those stated, and for the rest the move that usually goes with them."""
    known = [c for c in COLUMNS if c in stated]
    rest = [c for c in COLUMNS if c not in stated]
    out = pd.Series(stated, dtype=float).reindex(COLUMNS)
    if rest and known:
        cov = weekly.cov()
        out[rest] = cov.loc[rest, known].to_numpy() @ np.linalg.solve(cov.loc[known, known].to_numpy(), out[known].to_numpy())
    return out.fillna(0.0)


def replay_moves(levels: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, float]:
    """What each factor did between two dates. Those without prices then are left out."""
    out = {}
    for c in COLUMNS:
        move = price_move(levels[c], start, end, FACTORS.get(c, True))
        if move is not None:
            out[c] = move
    return out


def price_move(s: pd.Series, start: pd.Timestamp, end: pd.Timestamp, percent: bool = True) -> float | None:
    """Move between the last prices on or before two dates, or None if either is missing or over a week old."""
    s = s.dropna()
    ends = []
    for day in (start, end):
        past = s[:day]
        if past.empty or day - past.index[-1] > pd.Timedelta(days=7):
            return None
        ends.append(float(past.iloc[-1]))
    return _move(ends[1], ends[0], percent)


# ---------- sensitivities

def fit_sensitivity(ticker: str, closes: pd.Series, weekly: pd.DataFrame) -> Sensitivity | None:
    """Ridge regression of an asset's weekly moves on all factors together. None with under a year of history."""
    names = list(FACTORS)
    if ticker in DIRECT:
        return Sensitivity(np.array([float(n == DIRECT[ticker]) for n in names]), 1.0, len(weekly.tail(config.STRESS_WEEKS)), True)
    prices = _weekly_last(closes)
    data = weekly[names].tail(config.STRESS_WEEKS).assign(asset=_move(prices, prices.shift(1), True)).dropna()
    if len(data) < config.STRESS_MIN_WEEKS:
        return None
    x, y = data[names].to_numpy(), data["asset"].to_numpy()
    scale = x.std(axis=0)
    z, target = (x - x.mean(axis=0)) / scale, y - y.mean()
    beta = np.linalg.solve(z.T @ z + config.STRESS_RIDGE * len(z) * np.eye(len(names)), z.T @ target)
    total = float(target @ target)
    r2 = 1 - float(((target - z @ beta) ** 2).sum()) / total if total > 0 else 0.0
    return Sensitivity(beta / scale, r2, len(data))


# ---------- option pricing

def _cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(math.erf, otypes=[float])(np.asarray(x) / math.sqrt(2)))


def black_scholes(price, strike: float, years: float, vol, rate: float, right: str) -> np.ndarray:
    """European option value, no dividends. At or after expiry, what exercising is worth."""
    price = np.maximum(np.asarray(price, dtype=float), 1e-9)
    sign = 1 if right == "call" else -1
    if years <= 0:
        return np.maximum(sign * (price - strike), 0.0)
    spread = np.maximum(np.asarray(vol, dtype=float), 1e-4) * math.sqrt(years)
    d1 = (np.log(price / strike) + rate * years) / spread + spread / 2
    return sign * (price * _cdf(sign * d1) - strike * math.exp(-rate * years) * _cdf(sign * (d1 - spread)))


def _years(position: Position, today: pd.Timestamp) -> float:
    return (position.expiry - today).days / 365


def shocked_vol(implied_vol: float, vix_move, years: float) -> np.ndarray:
    """An option's volatility after the VIX moves by a percentage. The VIX covers 30 days, and longer-dated volatility
    moves less, by about the square root of time."""
    share = min(1.0, math.sqrt(30 / 365 / years)) if years > 0 else 1.0
    return implied_vol * (1 + np.maximum(np.asarray(vix_move, dtype=float), -60) / 100 * share)


# ---------- profit and loss

def position_value(p: Position, price: float | None, rate: float, today: pd.Timestamp) -> float | None:
    """What a position is worth now, in dollars. None without a price."""
    if p.kind == "cash":
        return p.quantity
    if price is None:
        return None
    if p.kind == "option":
        price = float(black_scholes(price, p.strike, _years(p, today), p.implied_vol, rate, p.right))
    return p.quantity * p.multiplier * price


def position_pnl(p: Position, price: float, move: float, vix_move: float, rate: float, today: pd.Timestamp) -> float:
    """Gain or loss if the asset (for options, the underlying) moves by `move` percent at once. A price can't go below zero."""
    if p.kind == "cash":
        return 0.0
    after = price * max(0.0, 1 + move / 100)
    if p.kind != "option":
        return p.quantity * p.multiplier * (after - price)
    years = _years(p, today)
    new = black_scholes(after, p.strike, years, shocked_vol(p.implied_vol, vix_move, years), rate, p.right)
    return p.quantity * p.multiplier * float(new - black_scholes(price, p.strike, years, p.implied_vol, rate, p.right))


@dataclass
class StressResult:
    pnl: pd.DataFrame       # rows: positions; columns: scenarios, then replays. Missing = couldn't be estimated
    shocks: pd.DataFrame    # rows: factors and VIX; columns: the same
    method: pd.DataFrame    # rows: positions; columns: replays ("actual", "estimated" or "")
    value: pd.Series        # dollars now, by position

    @property
    def totals(self) -> pd.Series:
        return self.pnl.sum()


def run_scenarios(positions: list[Position], closes: dict[str, pd.Series], fits: dict[str, Sensitivity | None],
                  levels: pd.DataFrame, weekly: pd.DataFrame, scenarios: dict[str, dict[str, float]],
                  replays: dict[str, tuple[pd.Timestamp, pd.Timestamp]], rate: float, today: pd.Timestamp) -> StressResult:
    """closes: daily by ticker, ending with today's price. A replay uses an asset's actual move if it traded then, and
    otherwise its sensitivities."""
    shocks = {name: fill_missing(stated, weekly) for name, stated in scenarios.items()}
    shocks.update({name: fill_missing(replay_moves(levels, *dates), weekly) for name, dates in replays.items()})
    labels = [p.label for p in positions]
    pnl = pd.DataFrame(np.nan, index=labels, columns=list(shocks))
    method = pd.DataFrame("", index=labels, columns=list(replays))
    value = pd.Series(np.nan, index=labels, dtype=float)
    for p in positions:
        price = float(closes[p.ticker].iloc[-1]) if p.ticker in closes else None
        worth = position_value(p, price, rate, today)
        if worth is None:
            continue
        value[p.label] = worth
        for name, shock in shocks.items():
            move, how = 0.0, ""
            if p.kind != "cash":
                actual = price_move(closes[p.ticker], *replays[name]) if name in replays else None
                fit = fits.get(p.ticker)
                if actual is not None:
                    move, how = actual, "actual"
                elif fit is not None:
                    move, how = float(fit.beta @ shock[list(FACTORS)].to_numpy()), "estimated"
                else:
                    continue
            pnl.loc[p.label, name] = position_pnl(p, price, move, shock[VIX], rate, today)
            if name in replays:
                method.loc[p.label, name] = how
    return StressResult(pnl, pd.DataFrame(shocks), method, value)


# ---------- simulation

@dataclass
class Simulation:
    returns: np.ndarray     # percent of the starting value, one per path
    first: pd.Timestamp     # weeks drawn from
    last: pd.Timestamp
    blocks: int             # different starting weeks that could be drawn

    @property
    def percentiles(self) -> dict[int, float]:
        return {q: float(np.percentile(self.returns, q)) for q in (5, 25, 50, 75, 95)}

    @property
    def chance_of_big_loss(self) -> float:
        return float((self.returns < -config.SIM_BIG_LOSS).mean())


def analog_block_weights(weekly: pd.DataFrame, picks: pd.DataFrame) -> np.ndarray:
    """Chance of starting a block in each week: an analog month's weight, shared by its weeks. Months without factor
    history get none. picks: Analogs.picks."""
    starts = weekly.index[:len(weekly) - config.SIM_BLOCK_WEEKS + 1].to_period("M")
    out = np.zeros(len(starts))
    for month, weight in zip(picks.index.to_period("M"), picks["weight"]):
        inside = starts == month
        if inside.any():
            out[inside] += weight / inside.sum()
    return out / out.sum() if out.sum() > 0 else out


def simulate(positions: list[Position], closes: dict[str, pd.Series], fits: dict[str, Sensitivity | None], weekly: pd.DataFrame,
             rate: float, today: pd.Timestamp, block_weights: np.ndarray | None = None) -> Simulation | None:
    """Portfolio returns over a quarter, from blocks of actual consecutive weeks so that factors keep moving together.
    Positions with no price or sensitivities are left out. None if nothing is left to simulate."""
    length, weeks = config.SIM_BLOCK_WEEKS, config.SIM_WEEKS
    count = len(weekly) - length + 1
    usable = [p for p in positions if p.kind == "cash" or (p.ticker in closes and fits.get(p.ticker) is not None)]
    if count < 1 or not usable or (block_weights is not None and not block_weights.sum() > 0):
        return None
    rng = np.random.default_rng(config.SIM_SEED)
    starts = rng.choice(count, size=(config.SIM_PATHS, math.ceil(weeks / length)), p=block_weights)
    index = (starts[:, :, None] + np.arange(length)).reshape(config.SIM_PATHS, -1)[:, :weeks]
    moves = weekly[list(COLUMNS)].to_numpy()[index]                        # path, week, factor
    vix = 100 * (np.cumprod(1 + moves[:, :, -1] / 100, axis=1) - 1)
    growth = {t: np.cumprod(np.maximum(0.0, 1 + moves[:, :, :-1] @ fits[t].beta / 100), axis=1)
              for t in {p.ticker for p in usable if p.kind != "cash"}}

    start, pnl = 0.0, np.zeros(config.SIM_PATHS)
    for p in usable:
        price = None if p.kind == "cash" else float(closes[p.ticker].iloc[-1])
        worth = position_value(p, price, rate, today)
        start += worth
        if p.kind == "cash":
            continue
        # An option that expires on the way is settled at that week's price
        week = weeks if p.kind != "option" else min(weeks, max(1, math.ceil((p.expiry - today).days / 7)))
        after = price * growth[p.ticker][:, week - 1]
        if p.kind == "option":
            years = max(0.0, _years(p, today) - week * 7 / 365)
            after = black_scholes(after, p.strike, years, shocked_vol(p.implied_vol, vix[:, week - 1], years), rate, p.right)
        pnl += p.quantity * p.multiplier * after - worth
    if start <= 0:
        return None
    drawn = np.arange(count) if block_weights is None else np.flatnonzero(block_weights)
    return Simulation(100 * pnl / start, weekly.index[drawn[0]], weekly.index[drawn[-1] + length - 1], len(drawn))
