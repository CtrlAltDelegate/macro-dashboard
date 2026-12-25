"""
Macro Drivers: fetch and rank recent macro-relevant headlines from reputable RSS feeds.
No API key required. Used to support the AI interpretation layer and PDF report.
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from typing import Any, Callable

log = logging.getLogger(__name__)

# RSS feeds: reputable business/macro sources (no auth). Third field: every item is macro-relevant
# (skip the keyword filter) — Fed press releases often have titles like "Minutes of ... meetings".
MACRO_RSS_FEEDS = [
    ("CNBC", "https://www.cnbc.com/id/100003114/device/rss/rss.html", False),
    ("CNBC Economy", "https://www.cnbc.com/id/20910258/device/rss/rss.html", False),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories", False),
    ("Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml", True),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml", False),
    ("NPR Business", "https://feeds.npr.org/1006/rss.xml", False),
]
FEED_TIMEOUT_S = 6

# Keywords that suggest macro relevance (Fed, rates, inflation, labor, etc.)
# Specific macro terms only: bare words like "bank", "debt" or "credit" matched company news
# (e.g. a bank's earnings or a personal-finance column).
MACRO_KEYWORDS = re.compile(
    r"\b(fed|federal reserve|fomc|powell|interest rates?|rate (?:cut|hike)s?|inflation|cpi|pce|"
    r"unemployment|jobless|jobs report|payrolls|labor market|gdp|recession|economy|economic|"
    r"treasur(?:y|ies) (?:yields?|market)|bond (?:yields?|market)|yield curve|"
    r"national debt|debt ceiling|budget deficit|fiscal|stimulus|tariffs?|trade war|"
    r"crude|oil prices?|opec|ecb|central banks?|monetary policy|quantitative (?:easing|tightening)|"
    r"retail sales|consumer spending|housing starts|credit spreads?|"
    # the currency, not "multimillion-dollar"
    r"(?<![-\w])(?:the|u\.s\.|us|strong(?:er)?|weak(?:er)?) dollar|dollar index)\b",
    re.I,
)


# The emailed brief is stricter than the dashboard: fewer headlines beats filler. A clear macro term is enough;
# vague words ("economy") need company, or lifestyle pieces like "the affiliate link economy" get in.
_CLEAR = re.compile(
    r"\b(fomc|powell|interest rates?|rate (?:cut|hike|increase|decision)s?|inflation|cpi|pce|unemployment|jobless|"
    r"jobs report|payrolls|labor market|gdp|recession|treasur(?:y|ies) (?:yields?|market)|bond (?:yields?|market)|"
    r"yield curve|debt ceiling|budget deficit|tariffs?|trade (?:war|deal|deficit)|export controls?|oil prices?|crude|"
    r"opec|ecb|central banks?|monetary policy|retail sales|consumer (?:spending|confidence|prices)|housing starts|"
    r"mortgage rates?|credit spreads?|dollar index|stock market|wall street|s&p 500|nasdaq)\b", re.I)
_VAGUE = re.compile(r"\b(fed|federal reserve|economy|economic|fiscal|stimulus|stocks|markets)\b", re.I)
# Reader-service pieces that mention markets in passing
_FILLER = re.compile(r"\b(post office|gifts?|holiday (?:hours|shopping)|(?:open|closed) (?:on|today|for)|how to|what to know|"
                     r"should (?:i|you|we)|my (?:wife|husband|son|daughter|mother|father|parents?|boss|ex))\b", re.I)
# The Fed's feed is mostly bank supervision and enforcement notices
_FED_POLICY = re.compile(r"\b(fomc|open market committee|monetary policy|federal funds|discount rate|beige book|"
                         r"economic projections|balance sheet)\b", re.I)
_BUSINESS = re.compile(r"\b(stocks?|shares|investors?|earnings|prices?|demand|supply|tariffs?|law|ban|regulators?|"
                       r"spending|contracts?|production|exports?|deal)\b", re.I)
# Yahoo sector -> words that put a headline in it. Covers every sector, so it says nothing about anyone's watchlist.
SECTOR_TERMS = {
    "Technology": r"semiconductors?|chip(?:s|makers?)?|artificial intelligence|ai|software|data cent(?:er|re)s?",
    "Energy": r"oil|crude|natural gas|lng|drillers?|refiner(?:y|ies)|opec",
    "Utilities": r"power grid|electricity|utilit(?:y|ies)|nuclear",
    "Healthcare": r"drug ?makers?|fda|biotech|medicare|medicaid|drug prices?|medical devices?",
    "Industrials": r"defen[cs]e spending|pentagon|aerospace|airlines?|railroads?|factor(?:y|ies)|manufacturing",
    "Financial Services": r"banks?|lenders?|insurers?|credit cards?",
    "Real Estate": r"real estate|home (?:sales|prices)|housing|reits?",
    "Basic Materials": r"copper|steel|alumin(?:i)?um|rare earths?|lithium|mining|gold",
    "Communication Services": r"streaming|telecoms?|social media|advertising",
    "Consumer Cyclical": r"retailers?|automakers?|car sales|e-commerce|travel demand",
    "Consumer Defensive": r"grocer(?:y|s|ies)|food prices|tobacco|beverages?",
    "Crypto": r"crypto(?:currency|currencies)?|bitcoin|ethereum|stablecoins?",
}


def brief_filter(sectors: set[str] = frozenset(), names: set[str] = frozenset()) -> Callable[[str, str, str], bool]:
    """keep(title, summary, source) for the emailed brief: macro and markets news, plus business news on the given
    Yahoo sectors or company names. Sectors and names come in at run time, so they never appear in code or logs."""
    terms = [SECTOR_TERMS[s] for s in sectors if s in SECTOR_TERMS]
    sector_re = re.compile(r"\b(" + "|".join(terms) + r")\b", re.I) if terms else None
    # Case-sensitive: some names are also ordinary words
    name_re = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b") if names else None

    def keep(title: str, summary: str, source: str) -> bool:
        if source == "Federal Reserve":
            return bool(_FED_POLICY.search(title))
        if _FILLER.search(title):
            return False
        text = f"{title} {summary}"
        if _CLEAR.search(title) or (_VAGUE.search(title) and _CLEAR.search(summary)):
            return True
        on_topic = (sector_re and sector_re.search(title)) or (name_re and name_re.search(title))
        return bool(on_topic and _BUSINESS.search(text))

    return keep


def _normalize_title(s: str) -> str:
    if not s or not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", s).strip()[:200]


def _snippet(desc: str, max_len: int = 180) -> str:
    if not desc or not isinstance(desc, str):
        return ""
    # Strip HTML
    text = re.sub(r"<[^>]+>", " ", desc)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rsplit(" ", 1)[0] + "..."


def _parse_date(entry: Any) -> datetime | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        val = getattr(entry, key, None)
        if val and len(val) >= 6:
            try:
                return datetime(*val[:6])
            except Exception:
                pass
    return None


def _fetch_feed(url: str) -> list:
    """One feed's entries ([] on any failure). requests gives us a timeout; feedparser alone can hang."""
    import feedparser
    import requests

    try:
        resp = requests.get(url, timeout=FEED_TIMEOUT_S, headers={"User-Agent": "MacroDashboard/1.0"})
        resp.raise_for_status()
        return feedparser.parse(resp.content).entries
    except Exception as e:
        log.warning("RSS feed failed %s: %s", url, e)
        return []


def fetch_recent_macro_news(
    max_articles: int = 12,
    max_age_days: int = 7,
    keep: Callable[[str, str, str], bool] | None = None,
) -> list[dict[str, str]]:
    """
    Fetch recent headlines from macro RSS feeds. Rank by recency and macro relevance.
    Returns list of dicts: title, source, date (iso), link, summary (1–2 sentences).
    keep(title, summary, source) replaces the default keyword test when given.
    """
    try:
        import feedparser  # noqa: F401
    except ImportError:
        return []

    cutoff = datetime.utcnow() - timedelta(days=max_age_days)
    candidates: list[tuple[datetime | None, str, dict]] = []

    # All feeds at once: total time ≈ the slowest feed, not the sum
    with ThreadPoolExecutor(max_workers=len(MACRO_RSS_FEEDS)) as pool:
        entries_by_feed = list(pool.map(lambda feed: _fetch_feed(feed[1]), MACRO_RSS_FEEDS))

    for (source_name, _url, always_macro), entries in zip(MACRO_RSS_FEEDS, entries_by_feed):
        for entry in entries[:15]:
            title = _normalize_title(entry.get("title") or "")
            if not title:
                continue
            link = (entry.get("link") or "").strip()
            desc = entry.get("summary", entry.get("description", ""))
            summary = _snippet(desc)
            pub = _parse_date(entry)
            # Prefer macro-relevant
            if keep is not None:
                if not keep(title, summary, source_name):
                    continue
            elif not always_macro and not MACRO_KEYWORDS.search(title + " " + summary):
                continue
            score = 2 if always_macro or MACRO_KEYWORDS.search(title) else 1  # macro term in the headline ranks first
            # Recency: newer = better
            if pub and pub.tzinfo:
                from datetime import timezone
                pub_utc = pub.astimezone(timezone.utc).replace(tzinfo=None)
            else:
                pub_utc = pub
            if pub_utc and pub_utc < cutoff:
                continue
            candidates.append((pub_utc, title, {
                "title": title,
                "source": source_name,
                "date": pub_utc.strftime("%Y-%m-%d") if pub_utc else "",
                "link": link,
                "summary": summary or "No summary.",
                "score": score,
            }))
        # end entries
    # end feeds

    # Dedupe by normalized title
    seen: set[str] = set()
    unique: list[tuple[datetime | None, str, dict]] = []
    for pub, title, d in candidates:
        key = title.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        unique.append((pub, title, d))

    # Sort: macro-relevant first, then by date (newest first)
    def _sort_key(x):
        pt = x[0]
        ts = pt.timestamp() if pt else 0.0
        return (-x[2].get("score", 0), -ts)
    unique.sort(key=_sort_key)

    out: list[dict[str, str]] = []
    for _pub, _title, d in unique[:max_articles]:
        out.append({k: v for k, v in d.items() if k != "score"})
    return out


def rank_macro_relevance(
    articles: list[dict[str, str]],
    max_return: int = 5,
) -> list[dict[str, str]]:
    """
    Rank and dedupe articles for diversity (prefer different sources/topics).
    Returns up to max_return articles.
    """
    if len(articles) <= max_return:
        return articles
    # Prefer diversity: take by source round-robin then fill
    by_source: dict[str, list[dict]] = {}
    for a in articles:
        src = a.get("source") or "Other"
        by_source.setdefault(src, []).append(a)
    result: list[dict[str, str]] = []
    used_sources: set[str] = set()
    while len(result) < max_return and (by_source or result):
        for src in list(by_source.keys()):
            if not by_source[src]:
                del by_source[src]
                continue
            result.append(by_source[src].pop(0))
            if len(result) >= max_return:
                break
        if len(result) >= max_return:
            break
        # If we've gone through and didn't add enough, take rest by order
        if not by_source:
            break
    return result[:max_return]
