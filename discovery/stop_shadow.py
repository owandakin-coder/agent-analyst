"""Shadow of a wider trailing stop on the Paper account's real stop exits.

Nothing is traded. For every stop the agent actually fired, this asks what a
wider stop would have received for the same shares. The idea came from exits
before FORWARD_FROM, so only later exits are evidence.

Daily bars: a day's low is tested against the high-water mark of earlier days,
and the rest of the exit day is not looked at.
"""
from __future__ import annotations

import re

import pandas as pd

SHADOW_PCT = 0.08
FORWARD_FROM = "2026-11-30"
STOP = re.compile(r"^TRAILING STOP triggered: (\S+) dropped [\d.]+% from high \$(\d+(?:\.\d+)?) "
                  r".*?now \$(\d+(?:\.\d+)?)")
SOLD = re.compile(r"^ORDER SUBMITTED \| SELL (\d+) (\S+) \|")


def stop_exits(events) -> list[dict]:
    """Stops that led to a submitted sell: time, ticker, shares, high and price."""
    waiting: dict[str, dict] = {}
    exits = []
    for stamp, text in sorted(events, key=lambda e: e[0] or ""):
        if match := STOP.match(text or ""):
            ticker, high, price = match.groups()
            waiting[ticker] = {"time": stamp, "ticker": ticker, "high": float(high), "price": float(price)}
        elif match := SOLD.match(text or ""):
            qty, ticker = int(match.group(1)), match.group(2)
            found = waiting.pop(ticker, None)
            if found and found["time"][:10] == stamp[:10]:
                exits.append({**found, "qty": qty})
    return exits


def shadow_one(exit_: dict, bars: pd.DataFrame, pct: float = SHADOW_PCT) -> dict:
    """bars: daily Open, High, Low, Close of the ticker."""
    day = pd.Timestamp(exit_["time"][:10])
    sold = exit_["price"]
    result = {**exit_, "shadow_price": None, "status": "no_data", "difference": 0.0}
    today = bars[bars.index == day]
    if len(today) and not (today["Low"].iloc[0] * 0.998 <= sold <= today["High"].iloc[0] * 1.002):
        return {**result, "status": "price_never_traded"}    # a bad quote fired it
    if sold <= exit_["high"] * (1 - pct):
        return {**result, "shadow_price": sold, "status": "same_moment"}
    high = exit_["high"]
    later = bars[bars.index > day].dropna(subset=["Open", "High", "Low", "Close"])
    for _, row in later.iterrows():
        level = high * (1 - pct)
        if row["Low"] <= level:
            price = float(min(row["Open"], level))           # a gap fills at the open
            return {**result, "shadow_price": price, "status": "stopped",
                    "difference": exit_["qty"] * (price - sold)}
        high = max(high, float(row["High"]))
    if later.empty:
        return result
    price = float(later["Close"].iloc[-1])
    return {**result, "shadow_price": price, "status": "still_held", "difference": exit_["qty"] * (price - sold)}


def summarize(rows: list[dict], pct: float = SHADOW_PCT, forward_from: str = FORWARD_FROM) -> dict:
    def part(chosen: list[dict]) -> dict:
        counted = [r for r in chosen if r["status"] in ("same_moment", "stopped", "still_held")]
        return {"exits": len(chosen), "counted": len(counted),
                "wider_better": sum(r["difference"] > 0 for r in counted),
                "wider_worse": sum(r["difference"] < 0 for r in counted),
                "still_held": sum(r["status"] == "still_held" for r in counted),
                "difference_usd": round(sum(r["difference"] for r in counted), 2)}

    return {"shadow_stop_pct": pct,
            "forward": part([r for r in rows if r["time"][:10] >= forward_from]),
            "history_that_suggested_it": part([r for r in rows if r["time"][:10] < forward_from])}


def run(events, download=None, pct: float = SHADOW_PCT) -> tuple[list[dict], dict]:
    exits = stop_exits(events)
    if not exits:
        return [], summarize([], pct)
    if download is None:
        import yfinance as yf

        def download(ticker, start):
            data = yf.download(ticker, start=start, auto_adjust=False, progress=False, multi_level_index=False)
            data.index = data.index.tz_localize(None)
            return data
    start = min(e["time"][:10] for e in exits)
    bars = {ticker: download(ticker, start) for ticker in sorted({e["ticker"] for e in exits})}
    rows = [shadow_one(e, bars[e["ticker"]], pct) for e in exits]
    return rows, summarize(rows, pct)
