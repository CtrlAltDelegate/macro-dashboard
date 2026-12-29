"""
Configuration: FRED series IDs and market tickers for the Macro Dashboard.
All data sources are free (FRED + Yahoo Finance).
"""
import os
from datetime import datetime, timedelta
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "cache"
EXPORTS_DIR = PROJECT_ROOT / "exports"
CACHE_DIR.mkdir(exist_ok=True)
EXPORTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Lookback options (sidebar + refresh script)
# ---------------------------------------------------------------------------
LOOKBACK_OPTIONS = ["1y", "3y", "5y", "10y", "Max"]


def lookback_to_observation_start(lookback: str) -> str | None:
    """Map lookback label to FRED observation_start (YYYY-MM-DD). None = Max (all data)."""
    if lookback == "Max":
        return None
    today = datetime.now().date()
    if lookback == "1y":
        start = today - timedelta(days=365)
    elif lookback == "3y":
        start = today - timedelta(days=3 * 365)
    elif lookback == "5y":
        start = today - timedelta(days=5 * 365)
    elif lookback == "10y":
        start = today - timedelta(days=10 * 365)
    else:
        return None
    return start.isoformat()


# ---------------------------------------------------------------------------
# Secrets: environment / .env first, then Streamlit secrets (root key or [section])
# ---------------------------------------------------------------------------
def get_secret(name: str) -> str:
    """Return a secret from the environment, else st.secrets (root-level or any section). '' if unset."""
    val = os.getenv(name, "")
    if val:
        return val
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name] or "")
        for section in st.secrets.values():
            if hasattr(section, "get") and section.get(name):
                return str(section.get(name))
    except Exception:
        pass  # no Streamlit, or no secrets.toml
    return ""


# ---------------------------------------------------------------------------
# FRED API (free key: https://fred.stlouisfed.org/docs/api/api_key.html)
# ---------------------------------------------------------------------------
FRED_API_KEY = get_secret("FRED_API_KEY")

# Chart 1 — Valuation Pressure Index
FRED_VALUATION = {
    "SP500": "SP500",           # S&P 500
    "UNRATE": "UNRATE",         # Unemployment rate
    "INFLATION": "CPIAUCSL",   # CPI (inflation proxy)
    "FEDFUNDS": "FEDFUNDS",    # Federal funds rate
    "M2": "M2SL",              # M2 money supply
}

# Chart 2 — Macro Risk Dashboard pillars
FRED_MACRO_RISK = {
    "GDP": "GDPC1",                    # Real GDP
    "UNEMPLOYMENT": "UNRATE",          # Unemployment rate
    "INFLATION": "CPIAUCSL",           # CPI
    "CREDIT_TIGHTENING": "NFCI",       # Chicago Fed NFCI
    "LIQUIDITY": "WALCL",              # Fed balance sheet (total assets)
    "CREDIT_STRESS": "BAMLH0A0HYM2",   # ICE BofA US HY OAS: shown as a reading; FRED only serves ~3 years of it
    "CREDIT_SCORE": "BAA10Y",          # Moody's Baa minus 10Y Treasury (daily since 1986): credit input to the score
}

# Chart 3 — Yield curve (10Y – 3M spread, plus 10Y – 2Y)
FRED_YIELD_CURVE = {
    "DGS10": "DGS10",     # 10-Year Treasury Constant Maturity Rate
    "DGS3MO": "DGS3MO",   # 3-Month Treasury Constant Maturity Rate
    "T10Y2Y": "T10Y2Y",   # 10-Year minus 2-Year Treasury spread (percentage points)
}

# Chart 4 — Global Liquidity (Fed balance sheet YoY) + Net liquidity
FRED_LIQUIDITY = {
    "WALCL": "WALCL",     # Fed total assets (balance sheet), weekly, millions USD
    "TGA": "WTREGEN",     # Treasury General Account, weekly, millions USD
    "RRP": "RRPONTSYD",   # Overnight reverse repo, daily, billions USD
}

# NBER recession indicator (monthly, 1 = recession) for chart shading
FRED_RECESSION = "USREC"

# Markets tab — Oil (FRED), Bitcoin (FRED then yfinance fallback)
FRED_OIL = "DCOILWTICO"   # WTI spot oil
FRED_BTC = "CBBTCUSD"     # Coinbase BTC/USD (FRED)
FRED_CPI = "CPIAUCSL"     # CPI (for oil overlay; also in FRED_MACRO_RISK as INFLATION)
FRED_REAL_YIELD = "DFII10"  # 10-Year TIPS yield (real yields for BTC overlay)

# Tab 3 — Rotation ladder (z-score normalized ratios). Order: risk-on → defensive.
ROTATION_LADDER_PAIRS = [
    ("ETH-USD", "BTC-USD"),  # ALTS/BTC
    ("BTC-USD", "SPY"),      # BTC/SPX
    ("SPY", "GLD"),          # SPX/Gold
    ("GLD", "TLT"),          # Gold/Bonds
]

# Market ratios (Yahoo Finance): (numerator, denominator, label)
MARKET_RATIO_PAIRS = [
    ("HG=F", "GC=F", "Copper/Gold"),     # growth (industrial demand) vs. safety
    ("RSP", "SPY", "Equal/Cap S&P"),     # breadth: equal-weight vs. cap-weight S&P 500
]

# Equity bear-market reference (Regimes & Bands tab) — long-history index tickers (Yahoo Finance)
EQUITY_CYCLE_TICKERS = {
    "S&P 500": "^GSPC",
    "NASDAQ Composite": "^IXIC",
}
BEAR_MARKET_THRESHOLD = 0.20  # 20%+ peak-to-trough decline

# Fiscal tab — deficit, debt, interest burden
# FYFSGDA188S = Federal Surplus or Deficit [-] as % of GDP (annual; deficit negative → use -series for Deficit % GDP)
# FYGFGDQ188S = Federal debt held by the public as % of GDP (quarterly). Not FYGFDPUN: that one is in millions of dollars
# A091RC1Q027SBEA = Federal interest payments, total rather than net of interest received (FRED has no current net series)
FRED_FISCAL = {
    "DEFICIT_PCT_GDP": "FYFSGDA188S",   # Surplus/Deficit as % GDP (deficit = negative)
    "DEBT_PCT_GDP": "FYGFGDQ188S",      # Debt held by the public as % of GDP
    "INTEREST": "A091RC1Q027SBEA",      # Interest payments (quarterly, billions, annual rate)
    "GDP": "GDP",                       # Quarterly GDP (billions, SAAR) for interest burden
}

# Model inputs: extra series for the Macro tab cards (key = FRED series ID)
FRED_MODEL_INPUTS = {
    "DGS2": "2-Year Treasury yield",
    "CPILFESL": "Core CPI (less food and energy)",
    "ICSA": "Initial jobless claims (weekly)",
    "SAHMREALTIME": "Sahm rule recession indicator (real-time, pp; >= 0.5 has signaled recessions)",
    "T10YIE": "10-Year breakeven inflation rate",
    "BAMLC0A0CM": "ICE BofA US investment-grade corporate OAS",
    "DTWEXBGS": "Nominal broad U.S. dollar index",
    "VIXCLS": "CBOE VIX",
    "DRTSCILM": "Net % of banks tightening C&I lending standards (large/mid firms, quarterly survey)",
    "THREEFYTP10": "10-year Treasury term premium (Kim-Wright)",
    "PERMIT": "New private housing units authorized by building permits (thousands, SAAR)",
    "MORTGAGE30US": "30-year fixed mortgage rate (weekly)",
}

# High-yield spread levels (%), used by the status chip, the chart lines and the API signal:
# below MODERATE is Low stress, from HIGH up is High
HY_OAS_MODERATE = 4.0
HY_OAS_HIGH = 6.0
# Macro radar's credit score: (spread %, risk 0-100) points joined by straight lines, then points of risk per % beyond
HY_RADAR_POINTS = ((0.0, 15.0), (3.0, 25.0), (7.0, 80.0))
HY_RADAR_SLOPE_ABOVE = 7.5

# Emailed brief only: FRED series beyond the ones above
FRED_BRIEF = {
    "DFII10": "DFII10",          # 10-Year TIPS (real) yield
    "DPRIME": "DPRIME",          # Bank prime loan rate
    "DFF": "DFF",                # Effective Fed funds rate
    "DFEDTARL": "DFEDTARL",      # Fed's target range, bottom
    "DFEDTARU": "DFEDTARU",      # ...and top
    "FEDTARMDLR": "FEDTARMDLR",  # Fed officials' longer-run rate, dated the day each set of projections came out
    "DCOILWTICO": "DCOILWTICO",  # WTI spot (fallback when Yahoo futures are unavailable)
}
# The Fed's target range (Scenarios tab)
FRED_POLICY = {"TARGET_LOWER": "DFEDTARL", "TARGET_UPPER": "DFEDTARU"}
# Fed odds: when a quote is too old, wide or noisy to use, and how far apart the sources may be
FUTURES_MAX_AGE = timedelta(days=5)  # covers a long weekend
FUTURES_PRICE_LIMITS = (75.0, 101.0)
FUTURES_MAX_ERROR = 4.0              # drop a decision if solving for it multiplies price errors by more than this
KALSHI_MAX_AGE = timedelta(hours=24)
KALSHI_MAX_SPREAD = 0.10
FED_ODDS_MAX_GAP = 0.10

# Macro state and historical analogs (Scenarios tab): long monthly series beyond the ones above
FRED_MACRO_STATE = {"CORE_PCE": "PCEPILFE", "TEN_YEAR": "GS10", "BILL_3M": "TB3MS", "BAA_YIELD": "BAA", "OIL_MONTHLY": "WTISPLC"}
# Series whose first-published values are archived, because they are revised later
VINTAGE_SERIES = ("UNRATE", "CPIAUCSL", "CPILFESL", "PCEPILFE", "GDPC1", "PERMIT", "ICSA", "NROU")
# Series whose publishers recalculate all of history, so never used in a backtest
REWRITTEN_SERIES = ("NFCI", "THREEFYTP10")
Z_LONG_MIN_MONTHS = 120
STATE_BORDERLINE = 0.25
STATE_MAX_AGE_MONTHS = 3
STRESS_CREDIT_Z = 1.5
STRESS_SAHM = 0.50
ANALOG_COUNT = 20
ANALOG_MIN_GAP = 6    # months between picks
ANALOG_EXCLUDE = 12   # latest months left out, since what followed them isn't complete

# Fed model (Scenarios tab): the CBO's normal unemployment rate, and the Fed's median longer-run rate
FRED_FED_MODEL = {"NORMAL_UNEMPLOYMENT": "NROU", "LONGER_RUN_RATE": "FEDTARMDLR"}
STOCKS = "^GSPC"                 # S&P 500 from Yahoo, since FRED's SP500 has only ten years
STOCKS_START = "1993-01-01"
FED_TEST_START = "2004-01-01"    # backtest from here; the penalty is chosen on earlier meetings only
FED_MIN_MEETINGS = 24
FED_PENALTIES = (0.3, 1.0, 3.0, 10.0, 30.0)
FORECAST_HORIZONS = (30, 7, 1)   # days before each decision that forecasts are saved
# Gaps between the model and Kalshi. The model starts with little weight because it is unproven.
GAP_MODEL_WEIGHT = 0.25
GAP_MIN_EDGE = 0.05              # dollars per $1 contract, after costs
KALSHI_FEE_RATE = 0.07           # x price x (1 - price) per contract
# What the model must do before its gaps lose the "Unproven" label. Don't loosen these to get there sooner.
GATE_MEETINGS = 24
GATE_HORIZON = 7
GATE_DRAWS = 10_000
GATE_SEED = 20270127

# Stress tests (Scenarios tab); the scenarios themselves are in scenarios.yaml
STRESS_WEEKS = 156       # history used for sensitivities
STRESS_MIN_WEEKS = 52
STRESS_RIDGE = 0.01      # light: steadies the estimates, since the factors move together
STRESS_WEAK_R2 = 0.30
SIM_WEEKS = 13
SIM_PATHS = 10_000
SIM_BLOCK_WEEKS = 4
SIM_SEED = 20270101
SIM_BIG_LOSS = 10.0      # percent

# Emailed brief only: market prices from Yahoo Finance (ticker: signal label)
BRIEF_MARKETS = {"DX-Y.NYB": "Dollar Index (DXY)", "CL=F": "Oil (WTI)", "GC=F": "Gold"}

# Emailed brief's "Strengths and weaknesses": US funds (all public) standing in for each part of the market
MARKET_AREAS = {
    "XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Health care", "XLI": "Industrials",
    "XLP": "Consumer staples", "XLY": "Consumer discretionary", "XLU": "Utilities", "XLB": "Materials",
    "XLRE": "Real estate", "XLC": "Communications", "SMH": "Semiconductors", "KRE": "Regional banks",
    "XHB": "Homebuilders", "IYT": "Transportation", "IWM": "Small companies", "EFA": "Foreign stocks",
}
# Emailed brief only: Fed officials' median projections for the end of each year
FED_PROJECTIONS = {"RATE": "FEDTARMD", "CORE_INFLATION": "JCXFEMD", "UNEMPLOYMENT": "UNRATEMD"}

# Expected unit and plausible range of every FRED series, in FRED's own units and signs (checked in models/units.py).
# Wide on purpose: each covers the series' full history with room to spare, so only a wrong scale trips it.
_PCT = "percent"
SERIES_LIMITS: dict[str, tuple[str, float, float]] = {
    "SP500": ("index points", 100, 50_000),
    "UNRATE": (_PCT, 0, 40),
    "CPIAUCSL": ("index, 1982-84 = 100", 10, 1_500),
    "CPILFESL": ("index, 1982-84 = 100", 10, 1_500),
    "FEDFUNDS": (_PCT, -2, 30),
    "DFF": (_PCT, -2, 30),
    "DFEDTARL": (_PCT, -2, 30),
    "DFEDTARU": (_PCT, -2, 30),
    "M2SL": ("billions of dollars", 100, 100_000),
    "GDPC1": ("billions of 2017 dollars", 1_000, 100_000),
    "GDP": ("billions of dollars", 100, 150_000),
    "NFCI": ("index, 0 = average", -5, 10),
    "WALCL": ("millions of dollars", 300_000, 40_000_000),
    "WTREGEN": ("millions of dollars", 1_000, 10_000_000),
    "RRPONTSYD": ("billions of dollars", 0, 10_000),
    "BAMLH0A0HYM2": (_PCT, 0, 30),
    "BAMLC0A0CM": (_PCT, 0, 15),
    "BAA10Y": (_PCT, 0, 15),
    "DGS10": (_PCT, -2, 25),
    "GS10": (_PCT, -2, 25),
    "TB3MS": (_PCT, -2, 25),
    "BAA": (_PCT, 0, 30),
    "PCEPILFE": ("index, 2017 = 100", 5, 1_000),
    "NROU": (_PCT, 1, 15),
    "FEDTARMDLR": (_PCT, 0, 15),
    "WTISPLC": ("dollars per barrel", -100, 500),
    "DGS2": (_PCT, -2, 25),
    "DGS3MO": (_PCT, -2, 25),
    "T10Y2Y": ("percentage points", -10, 10),
    "DFII10": (_PCT, -10, 15),
    "T10YIE": (_PCT, -5, 15),
    "THREEFYTP10": (_PCT, -5, 10),
    "MORTGAGE30US": (_PCT, 0, 30),
    "DPRIME": (_PCT, 0, 35),
    "ICSA": ("claims", 50_000, 20_000_000),
    "SAHMREALTIME": ("percentage points", -5, 20),
    "PERMIT": ("thousands of units", 100, 10_000),
    "DRTSCILM": ("net percent", -100, 100),
    "VIXCLS": ("index points", 1, 200),
    "DTWEXBGS": ("index, 2006 = 100", 40, 300),
    "DCOILWTICO": ("dollars per barrel", -100, 500),
    "CBBTCUSD": ("dollars", 1, 10_000_000),
    "USREC": ("0 or 1", 0, 1),
    "FYFSGDA188S": ("percent of GDP", -50, 20),
    "FYGFGDQ188S": ("percent of GDP", 5, 300),
    "A091RC1Q027SBEA": ("billions of dollars", 1, 10_000),
}


def fred_series_ids() -> list[str]:
    """Every FRED series used above, once each: what scripts/collect.py archives."""
    groups = (FRED_VALUATION, FRED_MACRO_RISK, FRED_YIELD_CURVE, FRED_LIQUIDITY, FRED_FISCAL, FRED_POLICY, FRED_MACRO_STATE, FRED_FED_MODEL,
              FRED_BRIEF)
    ids = [sid for group in groups for sid in group.values()]
    return list(dict.fromkeys(
        [*ids, *FRED_MODEL_INPUTS, FRED_RECESSION, FRED_OIL, FRED_BTC, FRED_CPI, FRED_REAL_YIELD]))


# Tickers the brief tracks: price moves only, never holdings. This repo is public, so keep personal tickers out of
# it: put them in the WATCHLIST secret / .env as "TICKER=Name, TICKER, ..." and they are added to these defaults.
DEFAULT_WATCHLIST = {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum"}


def watchlist() -> dict[str, str]:
    """{Yahoo ticker: display name}: the defaults plus the private WATCHLIST setting."""
    out = dict(DEFAULT_WATCHLIST)
    for item in get_secret("WATCHLIST").replace("\n", ",").split(","):
        ticker, _, name = item.partition("=")
        ticker = ticker.strip().upper()
        if ticker:
            out[ticker] = name.strip() or out.get(ticker, ticker)
    return out


# AI interpretation (optional): Anthropic Claude (CLAUDE_API_KEY or ANTHROPIC_API_KEY)
CLAUDE_API_KEY = get_secret("CLAUDE_API_KEY") or get_secret("ANTHROPIC_API_KEY")
