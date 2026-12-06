"""Fixed risk/context feature screen on trusted local caches; not a trading replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery import market_context


def run(data: dict) -> dict:
    closes = pd.DataFrame({t: f["close"] for t, f in data.items()}).sort_index()
    volumes = pd.DataFrame({t: f["volume"] for t, f in data.items()}).sort_index()
    days = pd.Series(closes.index, index=closes.index).groupby(closes.index.to_period("M")).last()
    observations = []
    for day in days:
        if str(day.date()) < "2017-01-01":
            continue
        issued = day + pd.Timedelta(days=1, hours=12)
        asof = issued.isoformat() + "+00:00"
        c = market_context.build(closes, volumes, asof)
        future = closes[closes.index.date > issued.date()].iloc[:22]
        if len(future) != 22 or "SPY" not in future:
            continue
        for ticker, f in c["features"].items():
            pair = future[[ticker, "SPY"]].to_numpy(float)
            if not np.isfinite(pair).all() or (pair <= 0).any():
                continue
            observations.append({"cohort": str(day.date()), "ticker": ticker, **f,
                "forward_drawdown": float(np.max(1 - pair[:, 0] / np.maximum.accumulate(pair[:, 0]))),
                "forward_excess": float(pair[-1, 0] / pair[0, 0] - pair[-1, 1] / pair[0, 1])})
    table = pd.DataFrame(observations)
    result = {"qualified": False, "execution_authority": False, "observations": len(table),
              "source_end": str(closes.index[-1].date()), "periods": {},
              "scope": "fixed_formulas_with_delayed_future_outcomes_no_parameter_tuning",
              "limitations": ["Selected-current-universe and revised adjusted-price biases remain.",
                              "Rank correlations do not establish portfolio profitability or independent samples.",
                              "This is a retrospective feature screen, not completed broker/Paper validation."]}
    for name, mask in (("2017_2024", table["cohort"] < "2025"), ("2025_plus", table["cohort"] >= "2025")):
        subset = table[mask]
        values = {}
        for feature, label in (("downside_volatility_63", "forward_drawdown"), ("residual_momentum_63", "forward_excess")):
            correlations = []
            for _, group in subset.groupby("cohort"):
                x = group[[feature, label]].dropna()
                if len(x) >= 5 and x[feature].nunique() > 1 and x[label].nunique() > 1:
                    correlations.append(float(x[feature].rank().corr(x[label].rank())))
            values[feature] = {"date_cohorts": len(correlations),
                "mean_cross_sectional_rank_correlation": float(np.mean(correlations)) if correlations else None}
        result["periods"][name] = values
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for p in sorted(args.cache.glob("*_*.pkl")):
        ticker = p.name.split("_")[0]
        if ticker == "VIX":
            continue
        f = pd.read_pickle(p)
        if {"close", "volume"}.issubset(f) and (ticker not in data or len(f) > len(data[ticker])):
            data[ticker] = f
    result = run(data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
