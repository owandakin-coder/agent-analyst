"""Historical screen of fixed research variants. Not a live execution replay or release gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery.improvement import EXPOSURE, VOL_TARGET, experiment_weights, scoped_order_report
from research_lab import advance_portfolio


def compare(data: dict, cost_bps: float = 10.0) -> dict:
    """Close t signals execute at open t+1. All legs share dates and costs.

    Weekly rebalancing, 50% ceiling and 8% ex-ante volatility target for every
    comparison. No broker rejections, intraday voting, stops or live sizing replay.
    """
    common = sorted(set.intersection(*(set(f.index) for f in data.values())))
    if len(common) < 253 or "SPY" not in data:
        raise ValueError("Need SPY and at least 253 aligned sessions")
    aligned = {t: f.loc[common] for t, f in data.items()}
    for frame in aligned.values():
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("Historical dates must be unique and increasing")
        values = frame[["close", "open"]].to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid historical prices")
    states, rows, active = {}, [], {}
    last_week = None
    for i in range(201, len(common)):
        day = pd.Timestamp(common[i])
        prices = {t: float(f["open"].iloc[i]) for t, f in aligned.items()}
        fresh = {t: f.iloc[:i] for t, f in aligned.items()}  # excludes execution day's close
        week = day.to_period("W-FRI")
        if week != last_week:
            active = experiment_weights(fresh, prices)
            vol = float(fresh["SPY"]["close"].pct_change().iloc[-60:].std() * np.sqrt(252))
            active["spy_risk_budget_v1"] = {"SPY": min(EXPOSURE, VOL_TARGET / vol)} if vol > 0 else {}
            last_week = week
        for name, target in active.items():
            previous = states.get(name)
            # Between weekly rebalances retain quantities; no free daily reset.
            weights = target
            if previous and previous.get("rebalance_week") == str(week):
                nav = previous["cash"] + sum(q * prices[t] for t, q in previous["quantities"].items())
                weights = {t: q * prices[t] / nav for t, q in previous["quantities"].items()}
            state, sample = advance_portfolio(previous, weights, prices, day.isoformat(), cost_bps=cost_bps)
            state["rebalance_week"] = str(week)
            states[name] = state
            rows.append({"date": str(day.date()), "strategy": name, "equity": sample["equity"],
                         "costs": sample["costs"], "exposure": sample["exposure"]})
    return {"rows": rows, "windows": summarize(rows), "cost_bps_one_way": cost_bps,
            "scope": "historical_shadow_screen_not_execution_replay",
            "limits": ["Today's selected universe creates survivorship/selection bias.",
                       "Adjusted historical opens, fractional shares and estimated fees are simulated.",
                       "No intraday stops, broker verification, rejections or complete live voting replay.",
                       "No candidate qualification, staging or release authority. Forward evidence is still required."]}


def summarize(rows):
    frame = pd.DataFrame(rows)
    windows = {}
    for label, start, end in (("2016-2019", "2016", "2019-12-31"), ("2020-2021", "2020", "2021-12-31"),
                              ("2022-2024", "2022", "2024-12-31"), ("2025+", "2025", "2099")):
        subset = frame[(frame["date"] >= start) & (frame["date"] <= end)]
        windows[label] = {}
        for name, group in subset.groupby("strategy"):
            eq = group["equity"].to_numpy()
            if len(eq) < 2:
                continue
            r = eq[1:] / eq[:-1] - 1
            windows[label][name] = {"sessions": len(eq), "from": group["date"].iloc[0], "to": group["date"].iloc[-1],
                                    "return_pct": float(100 * (eq[-1] / eq[0] - 1)),
                                    "max_drawdown_pct": float(100 * np.max(1 - eq / np.maximum.accumulate(eq))),
                                    "annualized_vol_pct": float(r.std(ddof=1) * np.sqrt(252) * 100),
                                    "estimated_costs_usd": float(group["costs"].iloc[-1] - group["costs"].iloc[0]),
                                    "mean_exposure_pct": float(100 * group["exposure"].mean())}
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, required=True, help="Directory of trusted local *_*.pkl DataManager cache")
    parser.add_argument("--orders", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for path in sorted(args.prices.glob("*_*.pkl")):
        ticker = path.name.split("_")[0]
        if ticker == "VIX" or ticker == "VIX_CONTEXT":
            continue
        frame = pd.read_pickle(path)  # trusted local cache, never untrusted uploads
        if {"close", "open"}.issubset(frame.columns):
            if ticker not in data or len(frame) > len(data[ticker]):
                data[ticker] = frame
    comparisons = {str(cost): compare(data, cost) for cost in (10, 20, 30)}
    results = {"historical": {cost: value["windows"] for cost, value in comparisons.items()},
               "research_only": True, "qualified": False,
               "scope": "historical_shadow_screen_not_execution_replay",
               "limits": comparisons["10"]["limits"]}
    if args.orders:
        orders = json.loads(args.orders.read_text(encoding="utf-8"))
        results["orders"] = scoped_order_report(orders)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "improvement-review.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
