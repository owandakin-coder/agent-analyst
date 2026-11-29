"""Daily, weekly and monthly Paper performance, trade lessons and decay alarms.

Everything comes from the agent's own log lines: account equity per cycle and the
broker's fill records.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

EQUITY = re.compile(r"^Portfolio \| Net Worth: \$([\d,]+) \| Cash: \$(-?[\d,]+) \| Drawdown: ([\d.]+)%")
FILL = re.compile(r"^BROKER FILL \| (\{.*\})$")
STOP = re.compile(r"^TRAILING STOP triggered: (\S+) ")


def equity_marks(events) -> pd.DataFrame:
    """Last account reading of every trading day: equity and invested share."""
    rows = []
    for stamp, text in events:
        if match := EQUITY.match(text or ""):
            equity, cash = (float(v.replace(",", "")) for v in match.group(1, 2))
            rows.append((pd.Timestamp(stamp[:19]), equity, cash))
    if not rows:
        return pd.DataFrame(columns=["equity", "invested"])
    table = pd.DataFrame(rows, columns=["time", "equity", "cash"]).sort_values("time")
    daily = table.groupby(table["time"].dt.normalize()).last()
    daily["invested"] = 1 - daily["cash"] / daily["equity"]
    return daily[["equity", "invested"]]


def period_report(equity: pd.Series, benchmarks: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Return per period ("D", "W-FRI" or "ME") next to the benchmarks over the same readings."""
    joined = pd.concat([equity.rename("account"), benchmarks], axis=1).dropna()
    if len(joined) < 2:
        return pd.DataFrame()
    ends = joined.resample(rule).last().dropna()
    if (ends.iloc[0] == joined.iloc[0]).all():   # the first period holds only the starting reading
        ends = ends.iloc[1:]
    marks = pd.concat([joined.iloc[:1], ends])
    return marks.pct_change().iloc[1:].dropna()


def round_trips(fills: list[dict], stop_orders: set[str] | None = None) -> list[dict]:
    """First-in-first-out closed trades from the broker's execution records."""
    lots: dict[str, list[list]] = {}
    closed = []
    for fill in sorted(fills, key=lambda f: f["transaction_time"]):
        symbol, side = fill["symbol"], str(fill["side"]).lower()
        qty, price = float(fill["qty"]), float(fill["price"])
        when = pd.Timestamp(fill["transaction_time"][:19])
        if side == "buy":
            lots.setdefault(symbol, []).append([qty, price, when])
            continue
        while qty > 1e-9 and lots.get(symbol):
            lot = lots[symbol][0]
            used = min(qty, lot[0])
            closed.append({"symbol": symbol, "qty": used, "entry": lot[1], "exit": price,
                           "entry_time": lot[2], "exit_time": when, "pnl": used * (price - lot[1]),
                           "return": price / lot[1] - 1, "holding_days": (when - lot[2]).days,
                           "order_id": fill.get("order_id")})
            lot[0] -= used
            qty -= used
            if lot[0] <= 1e-9:
                lots[symbol].pop(0)
    return closed


def trade_lessons(trades: list[dict], closes: pd.DataFrame, horizons=(5, 20)) -> dict:
    """What worked, what failed, and whether selling helped: the price after each exit."""
    if not trades:
        return {"trades": 0}
    table = pd.DataFrame(trades)
    for days in horizons:
        after = []
        for trade in trades:
            series = closes.get(trade["symbol"])
            later = series[series.index > trade["exit_time"].normalize()].dropna() if series is not None else []
            after.append(float(later.iloc[days - 1] / trade["exit"] - 1) if len(later) >= days else np.nan)
        table[f"after_{days}d"] = after
    wins, losses = table[table["pnl"] > 0], table[table["pnl"] <= 0]
    lessons = {
        "trades": int(len(table)), "win_rate": float(len(wins) / len(table)),
        "average_win": float(wins["return"].mean()) if len(wins) else None,
        "average_loss": float(losses["return"].mean()) if len(losses) else None,
        "profit_factor": float(wins["pnl"].sum() / -losses["pnl"].sum()) if losses["pnl"].sum() < 0 else None,
        "net_pnl": float(table["pnl"].sum()),
        "largest_loss": table.nsmallest(1, "pnl")[["symbol", "pnl", "return", "holding_days"]].to_dict("records"),
        "by_holding": {label: {"trades": int(len(g)), "net_pnl": float(g["pnl"].sum())}
                       for label, g in table.groupby(pd.cut(table["holding_days"], [-1, 2, 10, 30, 10_000],
                                                            labels=["0-2d", "3-10d", "11-30d", "30d+"]),
                                                     observed=True)},
    }
    for days in horizons:
        known = table[f"after_{days}d"].dropna()
        if len(known):
            # Negative mean = the price kept falling after the sale, so selling helped.
            lessons[f"price_{days}d_after_exit"] = {"trades": int(len(known)), "mean": float(known.mean()),
                                                    "share_that_rose": float((known > 0).mean())}
    return lessons


def decay_check(equity: pd.Series, benchmark: pd.Series, expected_daily: pd.Series | None = None,
                window: int = 63, paths: int = 20_000, seed: int = 7) -> dict:
    """Has the strategy stopped behaving like its own test results?

    OK / WATCH / BROKEN. Without a reference distribution only drawdown and the
    gap to the benchmark are judged; short histories are reported as such.
    """
    joined = pd.concat([equity, benchmark], axis=1).dropna()
    returns = joined.pct_change().dropna()
    if len(returns) < 20:
        return {"status": "INSUFFICIENT_DATA", "days": int(len(returns)), "reasons": []}
    recent = returns.iloc[-window:]
    own = float((1 + recent.iloc[:, 0]).prod() - 1)
    market = float((1 + recent.iloc[:, 1]).prod() - 1)
    path = (1 + returns.iloc[:, 0]).cumprod()
    drawdown = float(1 - path.iloc[-1] / max(path.max(), 1.0))
    reasons, severity = [], 0
    result = {"days": int(len(returns)), "window_days": int(len(recent)), "return": own,
              "benchmark_return": market, "drawdown": drawdown}
    if expected_daily is not None and len(expected_daily) > len(recent):
        rng = np.random.default_rng(seed)
        sample = expected_daily.dropna().to_numpy()
        block = 10
        starts = rng.integers(0, len(sample), size=(paths, int(np.ceil(len(recent) / block))))
        index = ((starts[:, :, None] + np.arange(block)) % len(sample)).reshape(paths, -1)[:, :len(recent)]
        curves = np.cumprod(1 + sample[index], axis=1)
        percentile = float((curves[:, -1] - 1 <= own).mean())
        peak = np.maximum.accumulate(np.maximum(curves, 1.0), axis=1)
        limit = float(np.percentile((1 - curves / peak).max(axis=1), 95))
        result.update({"return_percentile": percentile, "drawdown_95": limit})
        if percentile < 0.01:
            severity, _ = 2, reasons.append("return is below 99% of what the test results allow")
        elif percentile < 0.10:
            severity, _ = max(severity, 1), reasons.append("return is in the bottom 10% of the test results")
        if drawdown > limit:
            severity, _ = 2, reasons.append(f"drawdown {drawdown:.1%} beyond the 95th percentile {limit:.1%}")
    if own - market < -0.08:
        severity, _ = max(severity, 1), reasons.append(f"behind the benchmark by {market - own:.1%}")
    if drawdown >= 0.12:
        severity, _ = max(severity, 1), reasons.append(f"drawdown {drawdown:.1%}")
    result.update({"status": ("OK", "WATCH", "BROKEN")[severity], "reasons": reasons})
    return result


def fills_from_events(events) -> list[dict]:
    found = {}
    for _, text in events:
        if match := FILL.match(text or ""):
            fill = json.loads(match.group(1))
            found[fill["id"]] = fill
    return list(found.values())
