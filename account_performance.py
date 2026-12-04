"""Observed Paper account changes, kept separate from simulated strategy returns."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone
import math


def summarize_marks(marks: list[dict]) -> dict:
    groups = defaultdict(list)
    for mark in marks:
        scope = (mark.get("user_id"), mark.get("broker_account_id"))
        if not all(scope):
            raise ValueError("Every mark requires a user and broker account scope")
        stamp = datetime.fromisoformat(str(mark["observed_at"]).replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError("Mark timestamps must include a timezone")
        equity = float(mark["equity"])
        if not math.isfinite(equity) or equity <= 0:
            raise ValueError("Account equity must be finite and positive")
        groups[scope].append((stamp, equity, mark))
    reports = []
    for records in groups.values():
        records.sort(key=lambda row: row[0])
        if len({row[0] for row in records}) != len(records):
            raise ValueError("Duplicate account mark timestamps require reconciliation")
        latest = records[-1]

        def window(rows):
            first, last = rows[0], rows[-1]
            peak, drawdown = first[1], 0.0
            for _, equity, _ in rows:
                peak = max(peak, equity)
                drawdown = max(drawdown, 1 - equity / peak)
            benchmark = []
            for row in (first, last):
                try:
                    price = float(row[2].get("benchmark_price"))
                    benchmark.append(price if math.isfinite(price) and price > 0 else None)
                except (TypeError, ValueError):
                    benchmark.append(None)
            return {
                "first_observed_at": first[0].isoformat(),
                "last_observed_at": last[0].isoformat(),
                "marks": len(rows), "first_equity": first[1], "last_equity": last[1],
                "equity_change": last[1] - first[1],
                "equity_change_pct": 100 * (last[1] / first[1] - 1),
                "observed_max_drawdown_pct": 100 * drawdown,
                "spy_price_change_pct": 100 * (benchmark[1] / benchmark[0] - 1)
                    if all(benchmark) else None,
            }

        reports.append({
            "account": len(reports) + 1,
            "all_observations": window(records),
            "last_7_calendar_days": window([r for r in records if r[0] >= latest[0] - timedelta(days=7)]),
            "cashflow_adjusted": False,
            "strategy_profit_verified": False,
            "cash": latest[2].get("cash"),
        })
    return {
        "source": "paper_broker_snapshot",
        "scope": "separate_user_and_broker_account",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "accounts": reports,
        "limitations": [
            "Equity changes include possible transfers and manual activity, not verified strategy profit.",
            "Drawdown uses observed marks, not continuous broker prices. Actual fees are unverified.",
            "SPY is an aligned endpoint price comparison, not a dividend-adjusted or exposure-matched return.",
            "Strategy/configuration changes may occur inside a window. This report grants no release authority.",
        ],
    }
