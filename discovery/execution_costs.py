"""Scoped broker-fill diagnostics. No prices, fills or fee estimates are invented."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import math

from order_evidence import confirmed_fill


def positive(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (ValueError, TypeError):
        return None


def timestamp(value):
    try:
        d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return d.astimezone(timezone.utc) if d.tzinfo else None
    except (ValueError, TypeError):
        return None


def reference(price, quote: dict, *, captured_at: str) -> dict:
    return {"version": 1, "decision_price": positive(price), "captured_at": captured_at,
            "decision_source": quote.get("source"), "decision_timestamp": quote.get("timestamp"),
            "bid": positive(quote.get("bid")), "ask": positive(quote.get("ask")),
            "quote_timestamp": quote.get("quote_timestamp"), "observed_at": quote.get("observed_at"),
            "feed": quote.get("quote_feed", "unspecified"), "scope": "paper_execution_diagnostic"}


def submission_reference(event: dict | None) -> dict:
    """Runtime updates wrap their immutable submission payload; direct events also exist."""
    value = event
    for _ in range(3):
        if not isinstance(value, dict):
            break
        if isinstance(value.get("execution_reference"), dict):
            return value["execution_reference"]
        value = value.get("payload")
    return {}


def measure(row: dict) -> dict:
    qty, fill = confirmed_fill({"shares": row.get("quantity"), "filled_qty": row.get("filled_qty"),
                                "filled_avg_price": row.get("filled_avg_price")})
    decision = positive(row.get("requested_price"))
    if not qty or not row.get("broker_order_id"):
        return {"status": "unconfirmed_fill"}
    if row.get("side", "").upper() not in {"BUY", "SELL"} or not decision:
        return {"status": "missing_decision_reference"}
    sign = 1 if row["side"].upper() == "BUY" else -1
    result = {"status": "measured", "filled_qty": qty, "reference_notional": qty * decision,
              "shortfall_usd": sign * qty * (fill - decision),
              "shortfall_bps": sign * (fill / decision - 1) * 10000,
              "quote_status": "missing_quote", "spread_bps": None, "fill_vs_mid_bps": None,
              "reference_to_fill_seconds": None}
    ref = row.get("execution_reference") or submission_reference(row.get("submission_event"))
    bid, ask = positive(ref.get("bid")), positive(ref.get("ask"))
    quote_time, captured = timestamp(ref.get("quote_timestamp")), timestamp(ref.get("captured_at"))
    filled = timestamp(row.get("filled_at"))
    # A late duplicate/retry reference must not be joined to an earlier order.
    submitted = timestamp(row.get("submitted_at"))
    ref_price = positive(ref.get("decision_price"))
    same_reference = ref_price is not None and abs(ref_price / decision - 1) < 1e-8
    if same_reference and captured and submitted and captured <= submitted and filled and filled >= captured:
        result["reference_to_fill_seconds"] = (filled - captured).total_seconds()
    if ref and (not same_reference or not submitted or not captured or captured > submitted):
        result["quote_status"] = "reference_mismatch"
    elif bid and ask and ask >= bid and quote_time and captured:
        age = (captured - quote_time).total_seconds()
        if not 0 <= age <= 120:
            result["quote_status"] = "stale_or_future_quote"
        else:
            mid = (bid + ask) / 2
            result.update(quote_status="measured", spread_bps=(ask - bid) / mid * 10000,
                          fill_vs_mid_bps=sign * (fill / mid - 1) * 10000)
    elif ref:
        result["quote_status"] = "invalid_or_missing_quote"
    return result


def report(rows: list[dict]) -> dict:
    groups, excluded, seen = {}, Counter(), {}
    for row in rows:
        scope = tuple(str(row.get(k) or "") for k in ("user_id", "broker_connection_id", "broker_account_id"))
        if not all(scope):
            excluded["unscoped"] += 1
            continue
        if not row.get("broker_order_id"):
            excluded["unconfirmed_fill"] += 1
            continue
        identity = (*scope, str(row.get("broker_order_id") or ""))
        if identity in seen:
            if seen[identity] != row:
                raise ValueError("Conflicting cumulative order snapshots; select one latest broker record")
            excluded["duplicate"] += 1
            continue
        seen[identity] = row
        value = measure(row)
        if value["status"] != "measured":
            excluded[value["status"]] += 1
            continue
        groups.setdefault(scope, []).append(value)
    output = []
    for scope, values in groups.items():
        notional = sum(v["reference_notional"] for v in values)
        dollars = sum(v["shortfall_usd"] for v in values)
        quotes = [v for v in values if v["quote_status"] == "measured"]
        quote_notional = sum(v["reference_notional"] for v in quotes)
        output.append({"scope_hash": hashlib.sha256("\0".join(scope).encode()).hexdigest()[:16],
            "confirmed_orders": len(values), "reference_notional": notional,
            "shortfall_usd": dollars, "notional_weighted_shortfall_bps": dollars / notional * 10000,
            "quote_coverage": dict(Counter(v["quote_status"] for v in values)),
            "notional_weighted_spread_bps": sum(v["spread_bps"] * v["reference_notional"] for v in quotes) / quote_notional if quotes else None,
            "latency_observations": sum(v["reference_to_fill_seconds"] is not None for v in values)})
    return {"version": 1, "scopes": output, "excluded": dict(excluded), "qualified": False,
            "execution_authority": False, "actual_fees_verified": False,
            "limitations": ["Positive shortfall means worse than decision price; it includes price movement, not just fees/spread.",
                             "One cumulative snapshot per broker order; partial receipts are not summed as separate fills.",
                             "Quote feed may be IEX/unspecified, never assumed consolidated NBBO or executable depth.",
                             "Paper fills do not measure live market impact or guarantee real execution costs."]}
