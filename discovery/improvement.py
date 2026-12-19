"""Bounded strategy experiments and scoped broker-order diagnostics. No order authority."""
from __future__ import annotations

from collections import defaultdict, deque
import math

import numpy as np
import pandas as pd

EXPOSURE = 0.5
NAME_CAP = 0.1
VOL_TARGET = 0.08  # annualized portfolio target; exposure is never levered above 50%
VARIANTS = ("trend_momentum_v1", "trend_lowvol_v1", "spy_risk_budget_v1")


def scoped_order_report(orders: list[dict]) -> dict:
    groups = defaultdict(list)
    unscoped = 0
    for row in orders:
        scope = tuple(row.get(k) for k in ("user_id", "broker_connection_id", "broker_account_id"))
        if not all(scope):
            unscoped += 1
            continue
        groups[scope].append(row)
    return {"excluded_unscoped_orders": unscoped,
            "accounts": [{"account": i + 1, "cost_sensitivity":
                          {str(c): analyze_orders(group, c) for c in (0, 10, 20)}}
                         for i, group in enumerate(groups.values())]}


def forward_comparison(rows: list[dict], now=None) -> dict:
    """Reuse calendar/account/request pairing, but never grant release authority."""
    from model_registry import forward_gate

    versions = sorted({r.get("payload", {}).get("champion_id") for r in rows
                       if r.get("payload", {}).get("champion_id")})
    comparisons = []
    for version in versions:
        from discovery.core_regime import VARIANTS as CORE_VARIANTS
        from discovery.turnover_buffer import VARIANTS as BUFFER_VARIANTS
        pairs = [(v, VARIANTS[2]) for v in VARIANTS[:2]] + [(CORE_VARIANTS[0], CORE_VARIANTS[1]),(BUFFER_VARIANTS[0],BUFFER_VARIANTS[1])]
        for variant, reference in pairs:
            scoped = [r for r in rows if r.get("strategy") in (variant, reference)
                      and r.get("payload", {}).get("champion_id") == version]
            copied = [{**r, "strategy": "champion" if r["strategy"] == reference else variant}
                      for r in scoped]
            passed, report = forward_gate(copied, variant, version, now=now,
                                          minimum_sessions=20, require_benchmark=False)
            comparisons.append({"variant": variant, "comparison_base": version,
                                "reference_strategy": reference,
                                "comparison_passed": passed, **report})
    return {"qualified": False, "execution_authority": False,
            "purpose": "research review only; does not stage or release a model",
            "comparisons": comparisons,
            "state": "awaiting_forward_observations" if not comparisons else "observing"}


def experiment_weights(data: dict, prices: dict) -> dict:
    """200/50 trend, 126-session momentum, 60-session inverse-vol or momentum rank.

    Only supplied history is used. The two variants are fixed before observation,
    share the same volatility target, name cap and exposure ceiling.
    """
    candidates, histories = [], {}
    for ticker, frame in data.items():
        if ticker not in prices or "close" not in frame or len(frame) < 201:
            continue
        close = pd.to_numeric(frame["close"].iloc[-201:], errors="coerce")
        if not np.isfinite(close).all() or (close <= 0).any():
            continue
        if close.iloc[-1] <= close.iloc[-200:].mean() or close.iloc[-50:].mean() <= close.iloc[-200:].mean():
            continue
        returns = close.pct_change().iloc[-60:]
        vol = float(returns.std())
        if not math.isfinite(vol) or vol <= 0:
            continue
        momentum = float(close.iloc[-1] / close.iloc[-127] - 1)
        candidates.append((ticker, momentum, vol))
        histories[ticker] = returns
    result = {}
    for name in VARIANTS[:2]:
        chosen = sorted(candidates, key=lambda r: (-r[1], r[0]) if name == VARIANTS[0] else (r[2], r[0]))[:5]
        if not chosen:
            result[name] = {}
            continue
        # Equal name budgets avoid concentrating the whole allocation in one quiet name.
        weights = {t: NAME_CAP for t, _, _ in chosen}
        aligned = pd.concat({t: histories[t] for t in weights}, axis=1).dropna()
        if len(aligned) < 40:
            result[name] = {}
            continue
        port = aligned.mul(pd.Series(weights)).sum(axis=1)
        annual_vol = float(port.std() * np.sqrt(252))
        scale = min(1.0, VOL_TARGET / annual_vol) if annual_vol > 0 else 1.0
        result[name] = {t: w * scale for t, w in weights.items()}
    result[VARIANTS[2]] = {}
    if "SPY" in data and "SPY" in prices and "close" in data["SPY"]:
        close = pd.to_numeric(data["SPY"]["close"].iloc[-61:], errors="coerce")
        if len(close) == 61 and np.isfinite(close).all() and (close > 0).all():
            vol = float(close.pct_change().iloc[-60:].std() * np.sqrt(252))
            if math.isfinite(vol) and vol > 0:
                result[VARIANTS[2]] = {"SPY": min(EXPOSURE, VOL_TARGET / vol)}
    return result


def analyze_orders(orders: list[dict], cost_bps: float = 10.0) -> dict:
    """FIFO only within user/connection/account/ticker; missing opening lots stay unknown.

    Estimated costs are a sensitivity assumption, never measured broker fees.
    Only explicit confirmed fill quantities/prices count, never requested quantities.
    """
    if not math.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("Invalid cost assumption")
    scopes = {tuple(r.get(k) for k in ("user_id", "broker_connection_id", "broker_account_id")) for r in orders}
    if len(scopes) > 1:
        raise ValueError("Analyze each account scope separately")
    lots, seen, trades, slips = defaultdict(deque), {}, [], []
    unknown, excluded, confirmed, missing_evidence = 0.0, 0, 0, 0
    for row in sorted(orders, key=lambda r: r["created_at"]):
        scope = tuple(row.get(k) for k in ("user_id", "broker_connection_id", "broker_account_id"))
        if not all(scope):
            raise ValueError("Missing account scope")
        if row.get("status", "").lower() not in {"filled", "partially_filled"}:
            excluded += 1
            continue
        if row.get("filled_qty") is None or row.get("filled_avg_price") is None:
            missing_evidence += 1
            continue
        qty, price = float(row.get("filled_qty") or 0), float(row.get("filled_avg_price") or 0)
        if not all(math.isfinite(v) and v > 0 for v in (qty, price)):
            raise ValueError("Invalid confirmed fill")
        if row.get("quantity") is not None and qty > float(row["quantity"]) + 1e-9:
            raise ValueError("Confirmed quantity exceeds order quantity")
        identity = scope + (row["broker_order_id"],)
        evidence = (row["symbol"], row["side"].lower(), qty, price)
        if identity in seen:
            if seen[identity] != evidence:
                raise ValueError("Conflicting duplicate fill requires reconciliation")
            continue
        seen[identity] = evidence
        confirmed += 1
        side = row["side"].lower()
        if side not in {"buy", "sell"}:
            raise ValueError("Unsupported order side")
        requested = float(row.get("requested_price") or 0)
        if math.isfinite(requested) and requested > 0:
            slips.append(((1 if side == "buy" else -1) * (price / requested - 1) * 10000,
                          qty * requested))
        key = scope + (row["symbol"],)
        stamp = pd.Timestamp(row["created_at"])
        if side == "buy":
            lots[key].append([qty, price, stamp])
            continue
        while qty > 1e-9 and lots[key]:
            lot = lots[key][0]
            used = min(qty, lot[0])
            gross = used * (price - lot[1])
            costs = used * (price + lot[1]) * cost_bps / 10000
            trades.append({"symbol": row["symbol"], "qty": used, "gross_pnl": gross,
                           "estimated_cost": costs, "net_pnl_estimate": gross - costs,
                           "holding_days": (stamp - lot[2]).total_seconds() / 86400})
            lot[0] -= used
            qty -= used
            if lot[0] <= 1e-9:
                lots[key].popleft()
        unknown += max(0.0, qty)

    def aggregate(rows):
        gains = sum(max(0.0, t["net_pnl_estimate"]) for t in rows)
        losses = -sum(min(0.0, t["net_pnl_estimate"]) for t in rows)
        return {"matched_lots": len(rows), "gross_pnl": sum(t["gross_pnl"] for t in rows),
                "estimated_cost": sum(t["estimated_cost"] for t in rows),
                "net_pnl_estimate": gains - losses,
                "profit_factor_estimate": gains / losses if losses else None}

    return {"confirmed_orders": confirmed, "excluded_unconfirmed_orders": excluded,
            "excluded_missing_fill_evidence": missing_evidence,
            "unmatched_sold_shares": unknown, "matched_closed_lots": aggregate(trades),
            "by_symbol": {t: aggregate([x for x in trades if x["symbol"] == t])
                          for t in sorted({x["symbol"] for x in trades})},
            "by_holding": {label: aggregate([t for t in trades if low <= t["holding_days"] < high])
                           for label, low, high in (("0-2d", 0, 3), ("3-10d", 3, 11), ("11d+", 11, float("inf")))},
            "weighted_slippage_bps": sum(s * w for s, w in slips) / sum(w for _, w in slips) if slips else None,
            "cost_bps_one_way_assumption": cost_bps,
            "limitations": ["Matched FIFO lots only, not total strategy or account profit.",
                            "Opening holdings without a recorded buy are not assigned a fabricated cost basis.",
                            "Fees are estimated. Requested-price slippage is not exchange-quote execution shortfall."]}
