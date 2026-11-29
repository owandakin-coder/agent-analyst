"""Headline signals for the shortlist.

A word count, not a language model: it is recorded so that discovery.memory can
measure whether it predicts anything. It does not enter the ranking.
"""
from __future__ import annotations

import re

POSITIVE = re.compile(r"\b(beats?|raises?|raised|record|contract|awarded|wins?|partnership|approval|approved|"
                      r"upgrades?|upgraded|surges?|growth|expands?)\b", re.I)
NEGATIVE = re.compile(r"\b(miss(?:es|ed)?|cuts?|lawsuit|probe|investigation|recall|downgrades?|downgraded|"
                      r"plunges?|offering|dilution|bankruptcy|fraud|delay(?:s|ed)?|short seller)\b", re.I)


def tone(titles: list[str]) -> float:
    """(positive - negative) / matched words over the titles; 0 when nothing matches."""
    up = sum(len(POSITIVE.findall(t)) for t in titles)
    down = sum(len(NEGATIVE.findall(t)) for t in titles)
    return (up - down) / (up + down) if up + down else 0.0


def _titles(items) -> list[str]:
    titles = []
    for item in items or []:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        if content.get("title"):
            titles.append(str(content["title"]))
    return titles


def headline_signals(tickers: list[str]) -> dict[str, dict]:
    import yfinance as yf

    signals = {}
    for ticker in tickers:
        try:
            titles = _titles(yf.Ticker(ticker).news)
        except Exception:
            continue
        signals[ticker] = {"headlines": len(titles), "headline_tone": round(tone(titles), 3)}
    return signals
