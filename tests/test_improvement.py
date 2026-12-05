import numpy as np
import pandas as pd
import pytest

from discovery.improvement import experiment_weights, analyze_orders, scoped_order_report
from discovery.improvement_study import compare


def order(side, qty, price, stamp, **extra):
    return dict(user_id="u", broker_connection_id="c", broker_account_id="a", symbol="X",
                side=side, filled_qty=qty, filled_avg_price=price, created_at=stamp,
                status="filled", broker_order_id=stamp, **extra)


def test_fifo_partial_lots_costs_and_unknown_opening_positions():
    rows = [order("sell", 2, 90, "2026-01-01T00:00:00Z"),
            order("buy", 10, 100, "2026-01-02T00:00:00Z"),
            order("sell", 4, 110, "2026-01-03T00:00:00Z")]
    r = analyze_orders(rows, 10)
    assert r["unmatched_sold_shares"] == 2
    assert r["matched_closed_lots"]["gross_pnl"] == 40
    assert r["matched_closed_lots"]["estimated_cost"] == pytest.approx(.84)
    assert r["matched_closed_lots"]["net_pnl_estimate"] == pytest.approx(39.16)


def test_account_scope_cannot_match_or_pool_other_accounts():
    a = order("buy", 10, 100, "2026-01-01T00:00:00Z")
    b = order("sell", 10, 110, "2026-01-02T00:00:00Z")
    b["broker_account_id"] = "other"
    with pytest.raises(ValueError, match="separately"):
        analyze_orders([a, b])


def test_acceptance_and_duplicate_receipts_cannot_inflate_profit():
    a = order("buy", 10, 100, "2026-01-01T00:00:00Z")
    b = order("sell", 10, 110, "2026-01-02T00:00:00Z")
    pending = {**b, "status": "accepted"}
    r = analyze_orders([a, a, pending])
    assert r["confirmed_orders"] == 1
    assert r["matched_closed_lots"]["matched_lots"] == 0
    with pytest.raises(ValueError, match="Conflicting"):
        analyze_orders([a, {**a, "filled_qty": 5}])


def test_slippage_is_notional_weighted_and_sell_sign_is_correct():
    a = order("buy", 1, 101, "2026-01-01T00:00:00Z", requested_price=100)
    b = order("sell", 1, 99, "2026-01-02T00:00:00Z", requested_price=100)
    assert analyze_orders([a, b])["weighted_slippage_bps"] == pytest.approx(100)


def test_legacy_unscoped_and_missing_fill_fields_are_disclosed_not_fabricated():
    a = order("buy", 10, 100, "2026-01-01T00:00:00Z")
    unknown = {**a, "broker_account_id": None}
    incomplete = {**a, "broker_order_id": "no-evidence", "filled_qty": None}
    report = scoped_order_report([a, unknown, incomplete])
    assert report["excluded_unscoped_orders"] == 1
    assert report["accounts"][0]["cost_sensitivity"]["10"]["confirmed_orders"] == 1
    assert report["accounts"][0]["cost_sensitivity"]["10"]["excluded_missing_fill_evidence"] == 1


def histories(n=280):
    index = pd.bdate_range("2020-01-01", periods=n)
    return {t: pd.DataFrame({"open": p, "close": p}, index=index)
            for t, p in {"SPY": np.exp(np.arange(n) * .001 + np.sin(np.arange(n)) * .003),
                         "X": np.exp(np.arange(n) * .002 + np.sin(np.arange(n)) * .01)}.items()}


def test_fixed_experiments_reject_invalid_history_and_respect_name_and_total_caps():
    data = histories()
    result = experiment_weights(data, {"SPY": 1, "X": 1})
    for name, weights in result.items():
        assert weights and sum(weights.values()) <= .5
        assert max(weights.values()) <= (.5 if name == "spy_risk_budget_v1" else .1)
    data["X"].iloc[-1, data["X"].columns.get_loc("close")] = float("nan")
    assert all("X" not in w for w in experiment_weights(data, {"SPY": 1, "X": 1}).values())


def test_historical_screen_cannot_use_future_close_and_charges_costs():
    data = histories()
    original = compare(data)
    changed = {t: f.copy() for t, f in data.items()}
    changed["X"].iloc[-1, changed["X"].columns.get_loc("close")] *= 100
    assert compare(changed)["rows"] == original["rows"]
    zero_cost = compare(data, 0)
    for name in {r["strategy"] for r in original["rows"]}:
        paid = [r for r in original["rows"] if r["strategy"] == name]
        free = [r for r in zero_cost["rows"] if r["strategy"] == name]
        assert paid[-1]["costs"] > 0
        assert paid[-1]["equity"] < free[-1]["equity"]
        assert all(r["exposure"] <= .50000001 for r in paid)


def test_execution_day_close_cannot_change_that_mornings_allocations():
    data = histories()
    original = compare(data)["rows"][:3]
    data["X"].iloc[201, data["X"].columns.get_loc("close")] *= .01
    assert compare(data)["rows"][:3] == original


def test_shadow_variants_start_at_cost_only_and_keep_holdings_inside_week():
    from research_lab import evaluate_shadows
    data = histories()
    prices = {t: float(f["close"].iloc[-1]) for t, f in data.items()}
    state, samples = evaluate_shadows({}, data, prices, {}, timestamp="2026-12-07T15:00:00Z")
    experiment = [s for s in samples if s["strategy"] == "trend_momentum_v1"][0]
    assert experiment["return"] <= 0 and experiment["release_authority"] is False
    before = state["trend_momentum_v1"]["quantities"]
    changed = {t: f.assign(close=f["close"] * .001) for t, f in data.items()}
    later, _ = evaluate_shadows(state, changed, prices, {}, timestamp="2026-12-08T15:00:00Z")
    assert later["trend_momentum_v1"]["quantities"] == pytest.approx(before)


def test_forward_research_cannot_grant_execution_authority_even_after_comparison_passes():
    from datetime import datetime, timezone
    from discovery.improvement import forward_comparison
    assert forward_comparison([])["state"] == "awaiting_forward_observations"
    rows = []
    for i, day in enumerate(pd.bdate_range("2026-10-01", periods=25)):
        for strategy, eq in (("trend_momentum_v1", 100 * 1.01**i), ("spy_risk_budget_v1", 100)):
            rows.append(dict(user_id="u", broker_account_id="a", execution_request_id=str(i),
                             strategy=strategy, equity=eq, observed_at=f"{day:%Y-%m-%d}T16:00:00+00:00",
                             payload=dict(champion_id="m", source="shadow_simulation", schema_version=2, cost_bps=10)))
    r = forward_comparison(rows, now=datetime(2026, 12, 5, tzinfo=timezone.utc))
    assert r["comparisons"][0]["comparison_passed"] is True
    assert r["qualified"] is False and r["execution_authority"] is False
