"""Monthly US stock panel that keeps companies which later stopped trading.

Source: Alpaca (active and inactive assets, monthly bars). Coverage of delisted
names starts in 2016 and is not complete, so this reduces survivorship bias; it
does not remove it. The report states how many dead symbols had data.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

TRADING = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets/v2/stocks/bars"
# Delisted companies are usually re-labelled "OTC", so leaving it out would drop
# most failures; the price and volume filter removes the penny stocks.
EXCHANGES = {"NYSE", "NASDAQ", "AMEX", "OTC"}
REQUESTS_PER_MINUTE = 180             # the free data plan allows 200
NOT_COMMON = re.compile(r"\b(ETF|ETN|Fund|Trust|Warrants?|Units?|Rights?|Preferred|Depositary Shares?|Notes? due|"
                        r"ProShares|Direxion|iShares|SPDR|Invesco|Acquisition Corp)\b", re.I)
MIN_PRICE = 5.0
MIN_MONTHLY_DOLLAR_VOLUME = 100e6     # about 5 million dollars a day
DELISTING_RETURN = -0.30              # loss assumed beyond the last traded price


_pace_lock = threading.Lock()
_next_slot = [0.0]


def _pace() -> None:
    with _pace_lock:
        now = time.monotonic()
        wait = max(0.0, _next_slot[0] - now)
        _next_slot[0] = max(now, _next_slot[0]) + 60.0 / REQUESTS_PER_MINUTE
    if wait:
        time.sleep(wait)


def _get(url: str) -> dict:
    headers = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
               "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    for attempt in range(6):
        _pace()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise RuntimeError(f"Alpaca refused the credentials or the data feed (HTTP {exc.code})") from exc
            if exc.code in (400, 422):
                raise ValueError(exc.read().decode("utf-8", "replace")[:300]) from exc
            time.sleep(min(60, 2 ** attempt * (5 if exc.code == 429 else 1)))
        except OSError:
            time.sleep(2 ** attempt)
    raise RuntimeError("Alpaca request failed after retries")


def assets() -> pd.DataFrame:
    rows = []
    for status in ("active", "inactive"):
        for asset in _get(f"{TRADING}/assets?status={status}&asset_class=us_equity"):
            symbol = asset.get("symbol", "")
            if (asset.get("exchange") in EXCHANGES and re.fullmatch(r"[A-Z]{1,5}", symbol)
                    and not NOT_COMMON.search(asset.get("name", ""))):
                rows.append({"symbol": symbol, "status": status, "name": asset.get("name", "")})
    table = pd.DataFrame(rows)
    # A reused ticker appears twice; the bars are split on trading gaps later.
    return table.sort_values("status").drop_duplicates("symbol")


def _batch_bars(batch: list[str], adjustment: str, start: str) -> tuple[list[tuple], list[str]]:
    """(rows, rejected symbols) of one batch, following every page."""
    rows, token = [], None
    try:
        while True:
            params = {"symbols": ",".join(batch), "timeframe": "1Month", "start": start,
                      "end": (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                      "adjustment": adjustment, "feed": "sip", "limit": 10000}
            if token:
                params["page_token"] = token
            payload = _get(f"{DATA}?{urllib.parse.urlencode(params)}")
            for symbol, bars in (payload.get("bars") or {}).items():
                rows += [(symbol, b["t"][:7], float(b["c"]), float(b["v"])) for b in bars]
            token = payload.get("next_page_token")
            if not token:
                return rows, []
    except ValueError:          # one unknown symbol rejects the whole batch
        if len(batch) == 1:
            return [], list(batch)
        half = len(batch) // 2
        first, second = _batch_bars(batch[:half], adjustment, start), _batch_bars(batch[half:], adjustment, start)
        return first[0] + second[0], first[1] + second[1]


def monthly_bars(symbols: list[str], adjustment: str, start: str = "2016-01-01", chunk: int = 100,
                 workers: int = 8) -> pd.DataFrame:
    """Rows of symbol, month, close, volume for every requested symbol that has data."""
    rows, rejected = [], []
    batches = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    with ThreadPoolExecutor(workers) as pool:
        for n, (found, bad) in enumerate(pool.map(lambda b: _batch_bars(b, adjustment, start), batches), 1):
            rows += found
            rejected += bad
            if n % 20 == 0 or n == len(batches):
                print(f"{adjustment} bars: batch {n}/{len(batches)}, rows {len(rows)}", flush=True)
    if rejected:
        print(f"symbols rejected by the data API: {len(rejected)}", flush=True)
    return pd.DataFrame(rows, columns=["symbol", "month", "close", "volume"])


def split_reused(bars: pd.DataFrame, gap_months: int = 3) -> pd.DataFrame:
    """A ticker silent for several months and back again is treated as a new security."""
    bars = bars.sort_values(["symbol", "month"]).copy()
    index = pd.PeriodIndex(bars["month"], freq="M")
    ordinal = pd.Series(index.year * 12 + index.month, index=bars.index)
    new_life = ordinal.groupby(bars["symbol"]).diff() > gap_months
    life = new_life.groupby(bars["symbol"]).cumsum().astype(int)
    bars["security"] = np.where(life > 0, bars["symbol"] + "#" + life.astype(str), bars["symbol"])
    return bars


def to_panel(adjusted: pd.DataFrame, raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """month x security tables: adjusted close, forward return, tradable-at-formation."""
    adjusted = split_reused(adjusted)
    merged = adjusted.merge(raw.rename(columns={"close": "raw_close", "volume": "raw_volume"}),
                            on=["symbol", "month"], how="left")
    merged["dollar_volume"] = merged["raw_close"] * merged["raw_volume"]
    close = merged.pivot(index="month", columns="security", values="close").sort_index()
    close.index = pd.PeriodIndex(close.index, freq="M")
    current = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    close = close[close.index < current]                     # drop the unfinished month

    def table(column: str) -> pd.DataFrame:
        out = merged.pivot(index="month", columns="security", values=column).sort_index()
        out.index = pd.PeriodIndex(out.index, freq="M")
        return out.reindex(index=close.index, columns=close.columns)

    forward = close.shift(-1) / close - 1
    # The month a security stops trading (before the panel ends) costs the delisting loss.
    last_seen = close.apply(pd.Series.last_valid_index)
    for security, last in last_seen.items():
        if last is not None and last < close.index[-1]:
            forward.loc[last, security] = DELISTING_RETURN
    tradable = (table("raw_close") >= MIN_PRICE) & (table("dollar_volume") >= MIN_MONTHLY_DOLLAR_VOLUME)
    return {"close": close, "forward": forward, "tradable": tradable & close.notna(),
            "dollar_volume": table("dollar_volume")}


def yahoo_bars(data: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(adjusted, split-adjusted) long tables from a group_by="ticker" monthly download."""
    adjusted, raw = [], []
    for ticker in tickers:
        try:
            frame = data[ticker][["Close", "Adj Close", "Volume"]].dropna()
        except KeyError:
            continue
        for stamp, row in frame.iterrows():
            month = stamp.strftime("%Y-%m")
            adjusted.append((ticker, month, float(row["Adj Close"]), float(row["Volume"])))
            raw.append((ticker, month, float(row["Close"]), float(row["Volume"])))
    columns = ["symbol", "month", "close", "volume"]
    return (pd.DataFrame(adjusted, columns=columns).drop_duplicates(["symbol", "month"], keep="last"),
            pd.DataFrame(raw, columns=columns).drop_duplicates(["symbol", "month"], keep="last"))


def build_survivors(tickers: list[str], start: str = "2013-01-01", chunk: int = 200):
    """The same panel for TODAY'S listed companies only, from Yahoo.

    Survivorship biased: every company that failed is missing, so levels of
    return are inflated. Only comparisons between methods mean something.
    """
    import yfinance as yf

    parts_adjusted, parts_raw = [], []
    for i in range(0, len(tickers), chunk):
        batch = tickers[i:i + chunk]
        data = yf.download(batch, start=start, interval="1mo", auto_adjust=False, progress=False,
                           group_by="ticker", threads=True)
        adjusted, raw = yahoo_bars(data, batch)
        parts_adjusted.append(adjusted)
        parts_raw.append(raw)
        print(f"monthly bars {min(i + chunk, len(tickers))}/{len(tickers)}", flush=True)
    adjusted, raw = pd.concat(parts_adjusted), pd.concat(parts_raw)
    panel = to_panel(adjusted, raw)
    coverage = {"source": "yahoo, currently listed companies only (SURVIVORSHIP BIASED)",
                "requested": len(tickers), "with_bars": int(adjusted["symbol"].nunique()),
                "inactive_with_bars": 0, "securities": int(panel["close"].shape[1]),
                "months": int(panel["close"].shape[0]),
                "from": str(panel["close"].index[0]), "to": str(panel["close"].index[-1])}
    return panel, coverage


def build() -> tuple[dict[str, pd.DataFrame], dict]:
    table = assets()
    symbols = sorted(table["symbol"])
    adjusted = monthly_bars(symbols, "all")
    raw = monthly_bars(symbols, "raw")
    panel = to_panel(adjusted, raw)
    with_data = set(adjusted["symbol"])
    dead = set(table.loc[table["status"] == "inactive", "symbol"])
    last = panel["close"].apply(pd.Series.last_valid_index)
    coverage = {
        "assets": int(len(table)), "active": int((table["status"] == "active").sum()),
        "inactive": int(len(dead)), "with_bars": int(len(with_data)),
        "inactive_with_bars": int(len(dead & with_data)),
        "securities": int(panel["close"].shape[1]),
        "stopped_before_end": int((last < panel["close"].index[-1]).sum()),
        "months": int(panel["close"].shape[0]),
        "from": str(panel["close"].index[0]), "to": str(panel["close"].index[-1]),
    }
    return panel, coverage
