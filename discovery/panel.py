"""Monthly US stock panel that keeps companies which later stopped trading.

Source: Alpaca (active and inactive assets, monthly bars). Coverage of delisted
names starts in 2016 and is not complete, so this reduces survivorship bias; it
does not remove it. The report states how many dead symbols had data.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

TRADING = "https://paper-api.alpaca.markets/v2"
DATA = "https://data.alpaca.markets/v2/stocks/bars"
EXCHANGES = {"NYSE", "NASDAQ", "AMEX"}
NOT_COMMON = re.compile(r"\b(ETF|ETN|Fund|Trust|Warrants?|Units?|Rights?|Preferred|Depositary Shares?|Notes? due|"
                        r"ProShares|Direxion|iShares|SPDR|Invesco|Acquisition Corp)\b", re.I)
MIN_PRICE = 5.0
MIN_MONTHLY_DOLLAR_VOLUME = 100e6     # about 5 million dollars a day
DELISTING_RETURN = -0.30              # loss assumed beyond the last traded price


def _get(url: str) -> dict:
    headers = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"],
               "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    for attempt in range(6):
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


def monthly_bars(symbols: list[str], adjustment: str, start: str = "2016-01-01", chunk: int = 200) -> pd.DataFrame:
    """Rows of symbol, month, close, volume for every requested symbol that has data."""
    rows, rejected = [], []
    queue = [symbols[i:i + chunk] for i in range(0, len(symbols), chunk)]
    while queue:
        batch = queue.pop()
        token = None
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
                    break
        except ValueError:          # one unknown symbol rejects the whole batch
            if len(batch) == 1:
                rejected.append(batch[0])
            else:
                queue += [batch[:len(batch) // 2], batch[len(batch) // 2:]]
        time.sleep(0.35)            # stay under 200 requests a minute
    if rejected:
        print(f"symbols rejected by the data API: {len(rejected)}")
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
