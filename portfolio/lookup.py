"""Company name → Yahoo Finance ticker lookup, preferring Indian listings (NSE, then BSE)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import yfinance as yf

# Yahoo exchange codes for Indian venues, in order of preference.
INDIAN_EXCHANGES = {"NSI": "NSE", "BSE": "BSE"}
ALLOWED_TYPES = {"EQUITY", "ETF", "MUTUALFUND", "INDEX"}


@dataclass(frozen=True)
class TickerMatch:
    symbol: str
    name: str
    exchange: str
    quote_type: str

    @property
    def is_indian(self) -> bool:
        return self.symbol.endswith((".NS", ".BO")) or self.exchange in INDIAN_EXCHANGES.values()

    @property
    def display(self) -> str:
        return f"{self.symbol} · {self.name} ({self.exchange})"


def _yahoo_search(query: str, max_results: int) -> list[dict]:
    return yf.Search(query, max_results=max_results, news_count=0, lists_count=0, raise_errors=False).quotes


def _rank(match: TickerMatch) -> int:
    if match.symbol.endswith(".NS"):
        return 0
    if match.symbol.endswith(".BO"):
        return 1
    return 2


def search_tickers(
    query: str,
    max_results: int = 10,
    indian_only: bool = False,
    search_fn: Callable[[str, int], list[dict]] = _yahoo_search,
) -> list[TickerMatch]:
    """Searches Yahoo Finance for a company name or symbol.

    Results are ordered NSE first, then BSE, then other exchanges. If the query already looks like
    an exact Yahoo symbol (e.g. ``TCS.NS``) and the search finds nothing, it is returned as-is so
    the caller can still try to download it.
    """
    query = query.strip()
    if not query:
        return []

    try:
        raw = search_fn(query, max_results) or []
    except Exception:
        raw = []

    matches: list[TickerMatch] = []
    seen: set[str] = set()
    for q in raw:
        symbol = q.get("symbol")
        quote_type = str(q.get("quoteType", "")).upper()
        if not symbol or symbol in seen or (quote_type and quote_type not in ALLOWED_TYPES):
            continue
        seen.add(symbol)
        exch_code = q.get("exchange", "")
        exchange = INDIAN_EXCHANGES.get(exch_code) or q.get("exchDisp") or exch_code or "?"
        name = q.get("longname") or q.get("shortname") or symbol
        matches.append(TickerMatch(symbol=symbol, name=name, exchange=exchange, quote_type=quote_type or "EQUITY"))

    if indian_only:
        matches = [m for m in matches if m.is_indian]

    if not matches and query.upper().endswith((".NS", ".BO")) and " " not in query:
        matches = [
            TickerMatch(symbol=query.upper(), name=query.upper(), exchange="NSE" if query.upper().endswith(".NS") else "BSE", quote_type="EQUITY")
        ]

    return sorted(matches, key=_rank)
