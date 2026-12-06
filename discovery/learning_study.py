"""Chronological prequential evaluation on trusted historical price snapshots.

No historical fundamental/news values are synthesized. No broker execution or
Paper qualification follows from this technical-only, selected-universe screen.
"""
import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery import learning
from discovery.screener import technicals


def evaluate(events):
    forecasts = {r["id"]: r for r in events if r["kind"] == "forecast"}
    result = {}
    for period, first in (("all_oos", "1900"), ("2025_plus", "2025")):
        by_model = {}
        for outcome in events:
            row = forecasts.get(outcome.get("forecast_id"))
            if outcome["kind"] != "outcome" or outcome.get("status") != "resolved" or not row or row["issued_at"] < first:
                continue
            for name, p in row.get("models", {}).items():
                by_model.setdefault(name, {}).setdefault(row["issued_at"][:10], []).append(
                    ((p["probability"] - outcome["success"])**2,
                     abs(p["expected_net_excess"] - outcome["net_excess"])))
        result[period] = {name: {"cohorts": len(days), "predictions": sum(map(len, days.values())),
                                  "brier": float(np.mean([np.mean(v, axis=0)[0] for v in days.values()])),
                                  "mae_net_excess": float(np.mean([np.mean(v, axis=0)[1] for v in days.values()]))}
                          for name, days in by_model.items()}
    return result


def run(data: dict, root: Path, start="2017-01-01"):
    common = sorted(set.intersection(*(set(f.index) for f in data.values())))
    closes = pd.DataFrame({t: f.loc[common, "close"] for t, f in data.items()})
    days = pd.Series(common, index=common).groupby(pd.DatetimeIndex(common).to_period("M")).last()
    for count, day in enumerate(days):
        if str(day.date()) < start or len(closes.loc[:day]) < 253:
            continue
        issued = f"{day:%Y-%m-%d}T23:59:00+00:00"
        learning.resolve(root, closes, issued)
        snapshots = []
        spy = closes.loc[:day, "SPY"]
        for ticker, frame in data.items():
            if ticker == "SPY":
                continue
            past = frame.loc[:day]
            values = technicals(past["close"], past["volume"])
            if not values:
                continue
            values.update(market_trend=float(spy.iloc[-1] / spy.iloc[-200:].mean() - 1),
                          market_volatility=float(spy.pct_change().iloc[-60:].std() * np.sqrt(252)))
            snapshots.append({"ticker": ticker, "available_at": issued, "features": values,
                              "provenance": {"scope": "historical_technical_only_selected_universe"}})
        card = learning.record(root, snapshots, issued)
        if count % 12 == 0:
            print(f"{day:%Y-%m} cohorts={len(days)} resolved={card['resolved_rows']}", flush=True)
    end = (pd.Timestamp(common[-1]) + timedelta(days=2)).strftime("%Y-%m-%dT23:59:00+00:00")
    learning.resolve(root, closes, end)
    events = learning.read(root)
    result = {"metrics": evaluate(events), "qualified": False, "execution_authority": False,
              "source_end": str(common[-1].date()), "issued_events": len([r for r in events if r["kind"] == "forecast"]),
              "evaluation": "prior forecasts scored only after delayed outcomes, 7-calendar-day embargo, rolling 3-year training",
              "limitations": ["Historical technical-only screen, not broker/Paper execution.",
                              "Today's universe and revised adjusted prices carry survivorship/revision bias.",
                              "Fundamental/text models require separately timestamped forward snapshots.",
                              "Comparing fixed model families is not proof of profitable allocation or independent observations."]}
    root.mkdir(parents=True, exist_ok=True)
    (root / "learning-study.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for path in sorted(args.cache.glob("*_*.pkl")):
        if path.name.startswith("VIX"):
            continue
        ticker = path.name.split("_")[0]
        frame = pd.read_pickle(path)
        if {"close", "volume"}.issubset(frame.columns) and (ticker not in data or len(frame) > len(data[ticker])):
            data[ticker] = frame
    print(json.dumps(run(data, args.out), indent=2))


if __name__ == "__main__":
    main()
