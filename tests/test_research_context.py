import copy

import numpy as np
import pandas as pd
import pytest

from discovery import forecast_diagnostics, learning, market_context


def prices():
    dates = pd.bdate_range("2025-01-01", periods=240)
    r = .001 + np.sin(np.arange(240)) * .01
    base = 100 * np.cumprod(1+r)
    p = pd.DataFrame({t: base * k for t, k in (("A", 1), ("B", 2), ("C", 3), ("SPY", 4))}, index=dates)
    return p, pd.DataFrame(1e6, index=dates, columns=p.columns)


def test_context_ignores_today_and_future_and_has_no_authority():
    p, v = prices()
    asof = "2025-12-04T12:00:00Z"
    a = market_context.build(p, v, asof)
    future = p.index >= "2025-12-04"
    p.loc[future] = 1e9
    v.loc[future] = 1e9
    assert market_context.build(p, v, asof) == a
    assert a["coverage"]["valid"] == 3
    assert a["qualified"] is False and a["execution_authority"] is False
    assert a["features"]["A"]["beta_126"] == pytest.approx(1)
    assert abs(a["features"]["A"]["residual_momentum_63"]) < 1e-10
    # Three perfectly correlated stocks have three times the independent variance.
    assert a["basket"]["correlation_variance_multiplier"] == pytest.approx(3)


def test_missing_stale_and_invalid_data_are_not_invented():
    p, v = prices()
    p.loc[p.index[-1], "A"] = np.nan
    v.loc[v.index[-1], "B"] = 0
    asof = (p.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%dT12:00:00Z")
    r = market_context.build(p, v, asof)
    assert "A" in r["excluded"] and "A" not in r["features"]
    assert r["features"]["B"]["dollar_volume_median_20"] is None
    assert market_context.build(p, v, "2026-12-07T12:00:00Z")["status"] == "stale_prices"
    with pytest.raises(ValueError):
        market_context.build(pd.concat([p, p.iloc[-1:]]), v, asof)


def events():
    return [dict(id="a", kind="forecast", ticker="A", issued_at="2025-01-01T12:00:00Z",
                 models={"fixed": {"probability": .65}}),
            dict(id="o", kind="outcome", forecast_id="a", available_at="2025-02-10T23:59:00Z",
                 status="resolved", stock_return=.05, benchmark_return=.02)]


def test_cost_sensitivity_uses_frozen_probabilities_and_roundtrip_scenarios():
    e = events()
    r = forecast_diagnostics.audit(e, "2025-03-01T12:00:00Z")
    a = r["policy_cells"]["fixed|p>=0.6|cost=0bps"]
    b = r["policy_cells"]["fixed|p>=0.6|cost=100bps"]
    assert a["mean_net_excess"] - b["mean_net_excess"] == pytest.approx(.01)
    assert r["policy_cells"]["fixed|p>=0.7|cost=20bps"]["mean_net_excess"] is None
    assert a["sufficient_for_descriptive_review"] is False
    assert r["tested_policy_cells"] == 15 and r["qualified"] is False


def test_future_censored_duplicate_and_correlated_evidence():
    e = events()
    assert forecast_diagnostics.audit(e, "2025-02-01T12:00:00Z")["resolved"] == 0
    with pytest.raises(ValueError, match="Duplicate"):
        forecast_diagnostics.audit(e + [e[-1]], "2025-03-01T12:00:00Z")
    censored = copy.deepcopy(e)
    censored[-1]["stock_return"] = None
    assert forecast_diagnostics.audit(censored, "2025-03-01T12:00:00Z")["censored"] == 1
    many = []
    for i in range(150):
        f, o = copy.deepcopy(e)
        f["id"] = o["forecast_id"] = str(i)
        many += [f, o]
    r = forecast_diagnostics.audit(many, "2025-03-01T12:00:00Z")
    cell = r["policy_cells"]["fixed|p>=0.6|cost=20bps"]
    assert cell["date_cohorts"] == 1 and not cell["sufficient_for_descriptive_review"]


def test_context_is_preserved_but_cannot_change_model_inputs(tmp_path):
    snapshot = dict(ticker="A", available_at="2025-01-01T00:00:00Z", features={}, provenance={},
                    research_context={"model_input": False, "features": {"beta_126": 99}})
    learning.record(tmp_path, [snapshot], "2025-01-01T12:00:00Z")
    f = learning.read(tmp_path)[0]
    assert f["research_context"] == snapshot["research_context"]
    assert "beta_126" not in f["features"] and f["models"] == {}
