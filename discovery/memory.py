"""Long-term memory: what was predicted, why, and what then happened.

predictions.jsonl  one line per (date, ticker, strategy) with the reasons and scores
outcomes.jsonl     one line per resolved prediction and horizon
The scorecard measures every score component on those outcomes. Weights change
only after enough independent months show a component works, move at most part of
the way, and are proposals until the owner approves them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery.screener import WEIGHTS

HORIZONS = (21, 63, 126)           # trading days
MIN_MONTHS = 12                    # distinct prediction months before weights may move
MAX_SHIFT = 0.5                    # share of the way from the current weights
SIGNALS = [f"score_{name}" for name in WEIGHTS] + ["reward_to_risk", "headline_tone"]


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append(path: Path, rows: list[dict]) -> None:
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, default=float) + "\n" for row in rows)


def record(root: Path, ranking: pd.DataFrame, when: str, benchmark_price: float, top: int = 100,
           strategy: str = "screener-v1") -> int:
    """Stores the day's shortlist as predictions that each name beats SPY."""
    have = {(r["date"], r["ticker"], r["strategy"]) for r in _read(root / "predictions.jsonl")}
    rows = []
    for item in ranking.head(top).to_dict("records"):
        if (when, item["ticker"], strategy) in have:
            continue
        reasons = {key: item.get(key) for key in SIGNALS + ["rank", "themes", "market_cap", "volatility"]}
        rows.append({"date": when, "ticker": item["ticker"], "strategy": strategy, "price": float(item["price"]),
                     "benchmark_price": float(benchmark_price),
                     **{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in reasons.items()}})
    _append(root / "predictions.jsonl", rows)
    return len(rows)


def resolve(root: Path, closes: pd.DataFrame, benchmark: str = "SPY") -> int:
    """Adds outcomes for predictions whose horizon has passed.

    closes: daily adjusted closes (dates x tickers) including the benchmark. Both
    ends come from the same series, so splits and dividends cancel out.
    """
    done = {(r["date"], r["ticker"], r["strategy"], r["horizon"]) for r in _read(root / "outcomes.jsonl")}
    rows = []
    for item in _read(root / "predictions.jsonl"):
        ticker = item["ticker"]
        if ticker not in closes.columns:
            continue
        days = closes.index[closes.index >= pd.Timestamp(item["date"])]
        for horizon in HORIZONS:
            key = (item["date"], ticker, item["strategy"], horizon)
            if key in done or len(days) <= horizon:
                continue
            start, end = days[0], days[horizon]
            series = closes[ticker].loc[start:end].dropna()
            if series.empty or pd.isna(closes[ticker].loc[start]):
                continue
            # A name that stopped trading is scored at its last price, not dropped.
            change = float(series.iloc[-1] / series.iloc[0] - 1)
            market = float(closes[benchmark].loc[end] / closes[benchmark].loc[start] - 1)
            rows.append({"date": item["date"], "ticker": ticker, "strategy": item["strategy"], "horizon": horizon,
                         "return": change, "benchmark_return": market, "excess": change - market,
                         "stopped_trading": bool(series.index[-1] < end)})
    _append(root / "outcomes.jsonl", rows)
    return len(rows)


def scorecard(root: Path) -> dict:
    predictions = pd.DataFrame(_read(root / "predictions.jsonl"))
    outcomes = pd.DataFrame(_read(root / "outcomes.jsonl"))
    result = {"predictions": int(len(predictions)), "resolved": int(len(outcomes)), "horizons": {}}
    if predictions.empty or outcomes.empty:
        return result
    joined = outcomes.merge(predictions, on=["date", "ticker", "strategy"], how="left")
    for horizon, group in joined.groupby("horizon"):
        by_date = group.groupby("date")
        row = {
            "predictions": int(len(group)), "dates": int(group["date"].nunique()),
            "months": int(group["date"].str[:7].nunique()),
            "hit_rate_vs_spy": float((group["excess"] > 0).mean()),
            "mean_excess": float(by_date["excess"].mean().mean()),
            "median_excess": float(group["excess"].median()),
            "signals": {},
        }
        for signal in SIGNALS:
            if signal not in group:
                continue
            values = []
            for _, day in by_date:
                pair = day[[signal, "excess"]].apply(pd.to_numeric, errors="coerce").dropna()
                if len(pair) >= 20 and pair[signal].nunique() > 1:
                    values.append(pair[signal].rank().corr(pair["excess"].rank()))
            if values:
                row["signals"][signal] = {"mean_ic": float(np.mean(values)), "dates": len(values)}
        result["horizons"][str(int(horizon))] = row
    return result


def propose_weights(card: dict, current: dict[str, float] = WEIGHTS, horizon: str = "63") -> dict:
    """Shrunk move toward the components that have predicted excess return."""
    row = card.get("horizons", {}).get(horizon)
    if not row or row["months"] < MIN_MONTHS:
        have = row["months"] if row else 0
        return {"change": False, "reason": f"{have} of {MIN_MONTHS} months of resolved {horizon}-day outcomes",
                "weights": current}
    skill = {name: max(row["signals"].get(f"score_{name}", {}).get("mean_ic", 0.0), 0.0) for name in current}
    if sum(skill.values()) <= 0:
        return {"change": False, "reason": "no component has predicted excess return", "weights": current}
    target = {name: value / sum(skill.values()) for name, value in skill.items()}
    blended = {name: round((1 - MAX_SHIFT) * current[name] + MAX_SHIFT * target[name], 4) for name in current}
    return {"change": True, "reason": f"based on {row['months']} months", "weights": blended,
            "requires_owner_approval": True}


def missed_opportunities(universe: pd.DataFrame, closes: pd.DataFrame, since: str, top: int = 25) -> dict:
    """The biggest winners since a scan, and which filter kept each one out."""
    window = closes.loc[closes.index >= pd.Timestamp(since)]
    if len(window) < 2:
        return {}
    change = (window.ffill().iloc[-1] / window.bfill().iloc[0] - 1).dropna()
    winners = change.nlargest(top)
    reasons = universe.set_index("ticker")["excluded"].fillna("")
    rows = [{"ticker": t, "return": float(v), "excluded_by": reasons.get(t, "not_scanned") or "passed_filters"}
            for t, v in winners.items()]
    counts = pd.Series([r for row in rows for r in row["excluded_by"].split(";")]).value_counts()
    return {"since": since, "winners": rows, "reasons": counts.to_dict()}
