"""Cost and error sensitivity of frozen research forecasts, not a portfolio replay."""
import math

import numpy as np

from discovery.learning import stamp

COST_BPS = (0, 10, 20, 50, 100)
THRESHOLDS = (.5, .6, .7)


def audit(events: list[dict], asof: str) -> dict:
    now = stamp(asof)
    forecasts = {r["id"]: r for r in events if r["kind"] == "forecast" and stamp(r["issued_at"]) < now}
    rows, censored = [], 0
    seen = set()
    for o in events:
        f = forecasts.get(o.get("forecast_id"))
        if o["kind"] != "outcome" or not f or stamp(o["available_at"]) >= now:
            continue
        if f["id"] in seen:
            raise ValueError("Duplicate forecast outcome cannot inflate sensitivity evidence")
        seen.add(f["id"])
        if stamp(o["available_at"]) <= stamp(f["issued_at"]):
            raise ValueError("Outcome must follow forecast")
        if o.get("status") != "resolved":
            censored += 1
            continue
        try:
            valid = all(math.isfinite(float(o.get(k, float("nan")))) for k in ("stock_return", "benchmark_return"))
        except (ValueError, TypeError):
            valid = False
        if not valid:
            censored += 1
            continue
        rows.append((f, {**o, "stock_return": float(o["stock_return"]), "benchmark_return": float(o["benchmark_return"])}))
    result = {"version": "forecast_diagnostics_v1", "asof": now.isoformat(), "resolved": len(rows),
              "censored": censored, "qualified": False, "execution_authority": False,
              "policy_cells": {}, "scope": "posthoc_sensitivity_of_frozen_predictions",
              "limitations": ["No strategy selection, compounding, sizing or portfolio/Paper return is inferred.",
                              "Overlapping 21-session labels and correlated symbols are not independent evidence.",
                              "Costs are round-trip scenario assumptions, not broker-measured spread/fees.",
                              "Threshold comparisons are exploratory; selecting a winner needs new untouched forward data."]}
    names = sorted({n for f, _ in rows for n in f.get("models", {})})
    result["tested_policy_cells"] = len(names) * len(THRESHOLDS) * len(COST_BPS)
    for name in names:
        for threshold in THRESHOLDS:
            selected = []
            for f, o in rows:
                p = f.get("models", {}).get(name, {}).get("probability")
                if p is not None and math.isfinite(p) and threshold <= p <= 1:
                    selected.append((f, o))
            for cost in COST_BPS:
                groups = {}
                for f, o in selected:
                    groups.setdefault(f["issued_at"][:10], []).append(o["stock_return"] - o["benchmark_return"] - cost / 10000)
                means = [float(np.mean(v)) for _, v in sorted(groups.items())]
                result["policy_cells"][f"{name}|p>={threshold}|cost={cost}bps"] = {
                    "forecasts": len(selected), "date_cohorts": len(means),
                    "mean_net_excess": float(np.mean(means)) if means else None,
                    "recent_8_cohort_mean": float(np.mean(means[-8:])) if means else None,
                    "positive_cohort_fraction": float(np.mean(np.array(means) > 0)) if means else None,
                    "sufficient_for_descriptive_review": len(means) >= 12 and len(selected) >= 120}
    return result
