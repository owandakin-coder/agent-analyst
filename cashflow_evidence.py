"""Offline shape checks for asserted Paper activity exports, never broker verification."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import json


SCOPE = ("user_id", "broker_connection_id", "broker_account_id")
CATEGORIES = {"CSD": "deposits", "CSW": "withdrawals", "DIV": "dividends",
              "INT": "interest", "FEE": "fees", "DIVFEE": "fees", "FILL": "fills"}


def _stamp(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("Expected an aware timestamp")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Expected an aware timestamp")
    try:
        return result.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("Timestamp cannot be represented in UTC") from exc


def _amount(value):
    # Broker amounts are decimal strings; reject binary floats and booleans.
    if not isinstance(value, str) or len(value) > 40:
        raise ValueError("Expected a decimal string")
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal") from exc
    if (not result.is_finite() or not -12 <= result.as_tuple().exponent <= 18
            or result.copy_abs() > Decimal("1e18")):
        raise ValueError("Invalid decimal range or precision")
    return result


def review_evidence(evidence, *, expected_scope, window_start, window_end, now=None):
    """Validate an untrusted export against an independently supplied expected scope.

    Output contains static reason codes and aggregates only, never raw identifiers.
    Window is (start, end]. Coverage metadata is asserted, not authenticated.
    """
    now = _stamp(now) if now is not None else datetime.now(timezone.utc)
    start, end = _stamp(window_start), _stamp(window_end)
    if start >= end or end > now:
        raise ValueError("Expected a nonempty historical window")
    if not isinstance(expected_scope, dict) or any(
        not isinstance(expected_scope.get(k), str) or not expected_scope[k].strip() for k in SCOPE
    ):
        raise ValueError("Expected a complete user/connection/account scope")
    result = {
        "schema": 1, "status": "missing", "contract_valid": False,
        "provenance_verified": False, "coverage_verified": False,
        "cashflow_adjusted": False, "strategy_profit_verified": False,
        "issues": [], "unique_activities": 0, "duplicate_activities": 0,
        "date_only_activities": 0, "activity_counts": {},
        "asserted_activity_amounts_usd": None,
        "unverified_reasons": [
            "imported_metadata_is_not_authenticated_broker_provenance",
            "pagination_and_window_coverage_are_assertions_only",
            "manual_vs_strategy_activity_not_reconciled",
            "flow_time_equity_and_actual_fee_completeness_not_verified",
        ],
    }
    if evidence is None:
        result["issues"] = ["missing_activity_export"]
        return result
    issues = set()
    if not isinstance(evidence, dict):
        result.update(status="invalid", issues=["invalid_export_object"])
        return result
    if type(evidence.get("schema")) is not int or evidence["schema"] != 1:
        issues.add("unsupported_schema")
    scope = evidence.get("scope")
    if not isinstance(scope, dict) or any(scope.get(k) != expected_scope[k] for k in SCOPE):
        issues.add("scope_mismatch")
    if evidence.get("provider") != "alpaca" or evidence.get("environment") != "paper":
        issues.add("unsupported_provider_or_environment")
    if evidence.get("currency") != "USD":
        issues.add("unsupported_currency")
    if evidence.get("endpoint") != "/v2/account/activities" or evidence.get("activity_types") is not None:
        issues.add("filtered_or_unknown_endpoint")
    try:
        covered_start = _stamp(evidence.get("window_start"))
        covered_end = _stamp(evidence.get("window_end"))
        captured = _stamp(evidence.get("captured_at"))
        if covered_start > start or covered_end < end or covered_start >= covered_end:
            issues.add("window_not_covered")
        if captured < covered_end or captured > now:
            issues.add("invalid_capture_time")
    except (ValueError, TypeError):
        issues.add("invalid_export_timestamps")
    if evidence.get("pagination_complete") is not True:
        issues.add("pagination_not_asserted_complete")
    pages = evidence.get("page_count")
    if type(pages) is not int or pages < 1:
        issues.add("invalid_page_count")
    activities = evidence.get("activities")
    if not isinstance(activities, list):
        issues.add("invalid_activities")
        activities = []
    seen, counts, amounts = {}, Counter(), defaultdict(Decimal)
    for row in activities:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            issues.add("invalid_activity_identity")
            continue
        try:
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            issues.add("invalid_activity_object")
            continue
        if row["id"] in seen:
            result["duplicate_activities"] += 1
            if seen[row["id"]] != canonical:
                issues.add("conflicting_activity_identity")
            continue
        seen[row["id"]] = canonical
        # The USD envelope cannot override an explicit contradictory denomination.
        # Missing row currency remains an assertion inherited from the envelope.
        if "currency" in row and row["currency"] != "USD":
            issues.add("activity_currency_mismatch")
        # An envelope cannot override explicit contradictory row provenance.
        row_scope = row.get("scope", {})
        if (not isinstance(row_scope, dict)
                or any(k in row and row[k] != expected_scope[k] for k in SCOPE)
                or (isinstance(row_scope, dict) and any(
                    k in row_scope and row_scope[k] != expected_scope[k] for k in SCOPE))
                or ("account_id" in row and row["account_id"] != expected_scope["broker_account_id"])):
            issues.add("activity_scope_mismatch")
        kind = row.get("activity_type")
        if not isinstance(kind, str) or kind not in CATEGORIES:
            issues.add("unreviewed_activity_type")
            continue
        try:
            value = row.get("transaction_time") if kind == "FILL" else row.get("date")
            if kind != "FILL" and isinstance(value, str) and len(value) == 10:
                day = date.fromisoformat(value)
                result["date_only_activities"] += 1
                # Settlement date has no timezone or intraday ordering guarantee.
                # Do not assign midnight, sum it into a timed window, or discard it.
                if not (start.date() <= day <= end.date()):
                    issues.add("activity_outside_window")
            elif not (start < _stamp(value) <= end):
                issues.add("activity_outside_window")
        except (ValueError, TypeError):
            issues.add("invalid_activity_time")
        category = CATEGORIES[kind]
        counts[category] += 1
        if kind == "FILL":
            continue  # Trade settlement cash is never an external funding flow.
        try:
            amount = _amount(row.get("net_amount"))
            if (kind == "CSD" and amount <= 0) or (kind == "CSW" and amount >= 0):
                issues.add("transfer_sign_mismatch")
            with localcontext() as ctx:
                ctx.prec = 64
                amounts[category] += amount
        except ValueError:
            issues.add("invalid_activity_amount")
    result.update(unique_activities=len(seen), activity_counts=dict(sorted(counts.items())))
    if result["date_only_activities"]:
        result["unverified_reasons"].append("date_only_settlement_cannot_align_intraday_equity")
    # Avoid publishing partial totals as if the full export had been classified.
    if not issues:
        result["asserted_activity_amounts_usd"] = {k: format(v, "f") for k, v in sorted(amounts.items())}
    result.update(status="invalid" if issues else "shape_valid_unverified",
                  contract_valid=not issues, issues=sorted(issues))
    return result
