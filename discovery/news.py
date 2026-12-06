"""Headline signals for the shortlist.

A word count, not a language model: it is recorded so that discovery.memory can
measure whether it predicts anything. It does not enter the ranking.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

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


def available_items(items, asof: datetime) -> list[dict]:
    """Only timestamped, recent headlines known by the snapshot time can be learned."""
    rows, seen = [], set()
    for item in items or []:
        content = item.get("content") if isinstance(item.get("content"), dict) else item
        title = str(content.get("title", "")).strip()[:500]
        raw = content.get("pubDate") or content.get("providerPublishTime")
        try:
            published = datetime.fromtimestamp(raw, timezone.utc) if isinstance(raw, (float, int)) else datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
            if published.tzinfo is None or not asof - timedelta(days=7) <= published <= asof:
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        if title and title not in seen:
            seen.add(title)
            rows.append({"title": title, "published_at": published.isoformat()})
    return rows[:10]


def headline_signals(tickers: list[str], asof: datetime | None = None) -> dict[str, dict]:
    import yfinance as yf

    signals = {}
    asof = asof or datetime.now(timezone.utc)
    for ticker in tickers:
        try:
            items = available_items(yf.Ticker(ticker).news, asof)
            titles = [r["title"] for r in items]
        except Exception:
            continue
        signals[ticker] = {"headlines": len(titles), "headline_tone": round(tone(titles), 3) if titles else None,
                           "headline_items": items, "asof": asof.isoformat(), "method": "lexical_not_validated_sentiment"}
    return signals
