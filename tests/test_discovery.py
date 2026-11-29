"""Offline tests of the research package: no look-ahead, honest statistics."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from discovery import memory, metrics, panel, performance, screener, sec_data
from discovery import etf_study, panel_study


def _monthly(values, start="2015-01"):
    index = pd.period_range(start, periods=len(values), freq="M").to_timestamp(how="end").normalize()
    return pd.Series(values, index=index)


# ── statistics ──────────────────────────────────────────────────────────────

def test_summary_matches_hand_values():
    r = _monthly([0.10, -0.50] + [0.0] * 10)
    result = metrics.summary(r)
    assert result["total"] == pytest.approx(1.1 * 0.5 - 1)
    assert result["max_drawdown"] == pytest.approx(0.5)
    assert result["profit_factor"] == pytest.approx(0.2)


def test_deflated_sharpe_punishes_many_trials():
    rng = np.random.default_rng(3)
    r = _monthly(rng.normal(0.01, 0.03, 120))
    assert metrics.deflated_sharpe(r, 2, 0.5) > metrics.deflated_sharpe(r, 500, 0.5)


def test_investor_with_no_market_movement_loses_only_the_fees():
    flat = pd.DataFrame({"x (hold)": _monthly([0.0] * 120)})
    result = metrics.simulate_investor(flat, active={"x (hold)": False}, months=60, paths=100)
    row = result["strategies"]["x (hold)"]
    assert row["p50"] == pytest.approx(60_000 * (1 - 0.0025) ** 2)
    assert row["p_loss"] == 1.0 and row["p_reach_1000000"] == 0.0


def test_active_tax_is_charged_yearly_and_costs_more():
    steady = _monthly([0.01] * 120)
    frame = pd.DataFrame({"held": steady, "traded": steady})
    rows = metrics.simulate_investor(frame, active={"held": False, "traded": True}, months=60, paths=50)["strategies"]
    assert 60_000 < rows["traded"]["p50"] < rows["held"]["p50"]


# ── ETF strategies ──────────────────────────────────────────────────────────

def _prices(n=60):
    index = _monthly([0] * n).index
    rng = np.random.default_rng(5)
    data = {t: 100 * np.exp(np.cumsum(rng.normal(0.005, 0.04, n))) for t in etf_study.ETFS}
    return pd.DataFrame(data, index=index)


def test_weights_decided_this_month_earn_next_month_only():
    prices = _prices(6)
    returns = prices.pct_change()
    weights = pd.DataFrame(0.0, index=prices.index[2:], columns=prices.columns)
    weights.loc[prices.index[3], "SPY"] = 1.0
    net = etf_study.net_returns(weights, returns, returns["BIL"] * 0, cost=0.0)
    assert net.loc[prices.index[4]] == pytest.approx(returns.loc[prices.index[4], "SPY"])
    assert net.loc[prices.index[3]] == 0.0


def test_costs_are_charged_on_entry_and_changes():
    prices = _prices(6)
    flat = prices.pct_change() * 0
    net = etf_study.net_returns(etf_study.hold(prices, {"SPY": 1.0}), flat, flat["BIL"], cost=0.001)
    assert net.iloc[0] == pytest.approx(-0.001) and (net.iloc[1:] == 0).all()


@pytest.mark.parametrize("build", [
    lambda p: etf_study.rotation(p, 3, 1, True),
    lambda p: etf_study.trend_filter(p, "SPY"),
    lambda p: etf_study.vol_target(p, "QQQ"),
])
def test_signals_do_not_use_the_future(build):
    prices = _prices(60)
    changed = prices.copy()
    changed.iloc[40:] *= 3
    pd.testing.assert_frame_equal(build(prices).loc[:prices.index[39]], build(changed).loc[:prices.index[39]])


def test_no_strategy_borrows():
    prices = _prices(60)
    for weights in (etf_study.vol_target(prices, "SPY"), etf_study.rotation(prices, 6, 2, False)):
        assert weights.sum(axis=1).max() <= 1.0 + 1e-9 and weights.min().min() >= 0


def test_walk_forward_picks_from_the_past_only():
    good_then_bad = _monthly([0.02, 0.01] * 12 + [-0.05, -0.04] * 6)
    steady = _monthly([0.004, -0.003] * 18)
    out, picks = etf_study.walk_forward({"a": good_then_bad, "b": steady}, train=24, step=12)
    assert picks[0]["picked"] == "a" and out.iloc[0] == -0.05 and len(out) == 12


# ── panel with companies that stopped trading ──────────────────────────────

def _bars(rows):
    return pd.DataFrame(rows, columns=["symbol", "month", "close", "volume"])


def test_dead_company_keeps_its_loss():
    months = [str(m) for m in pd.period_range("2020-01", periods=6, freq="M")]
    rows = [("LIVE", m, 20.0, 1e7) for m in months] + [("DEAD", m, 20.0 - i, 1e7) for i, m in enumerate(months[:3])]
    built = panel.to_panel(_bars(rows), _bars(rows))
    last = pd.Period(months[2], "M")
    assert built["forward"].loc[last, "DEAD"] == panel.DELISTING_RETURN
    assert built["forward"].loc[pd.Period(months[0], "M"), "DEAD"] == pytest.approx(19 / 20 - 1)


def test_reused_ticker_is_not_one_history():
    rows = [("ABC", "2020-01", 10.0, 1.0), ("ABC", "2020-02", 11.0, 1.0), ("ABC", "2021-01", 500.0, 1.0)]
    split = panel.split_reused(_bars(rows))
    assert split["security"].tolist() == ["ABC", "ABC", "ABC#1"]


def test_formation_filter_uses_raw_price_and_dollar_volume():
    rows = [("AAA", "2020-01", 50.0, 1e7), ("BBB", "2020-01", 2.0, 1e9), ("CCC", "2020-01", 50.0, 10.0)]
    built = panel.to_panel(_bars(rows), _bars(rows))
    row = built["tradable"].iloc[0]
    assert row["AAA"] and not row["BBB"] and not row["CCC"]


def _synthetic_panel(names=60, months=66, seed=1):
    rng = np.random.default_rng(seed)
    index = pd.period_range("2016-01", periods=months, freq="M")
    rows = []
    for i in range(names):
        price = 50 * np.exp(np.cumsum(rng.normal(0.008, 0.08, months)))
        rows += [(f"S{i:02d}", str(m), p, 5e7) for m, p in zip(index, price)]
    return panel.to_panel(_bars(rows), _bars(rows))


def test_model_predictions_ignore_later_data():
    from sklearn.linear_model import Ridge

    built = _synthetic_panel()
    table = panel_study.long_table(built, panel_study.features(built))
    cut = pd.Period("2020-06", "M")
    first = panel_study.walk_forward_predictions(table, lambda: Ridge())
    changed = table.copy()
    later = changed.index.get_level_values("month") >= cut
    changed.loc[later, ["forward", "target"]] = 0.99
    second = panel_study.walk_forward_predictions(changed, lambda: Ridge())
    keep = first.index.get_level_values("month") <= cut
    np.testing.assert_allclose(first[keep], second[keep])


def test_weights_are_long_only_and_never_levered():
    built = _synthetic_panel()
    table = panel_study.long_table(built, panel_study.features(built))
    weights = panel_study.overlapping(panel_study.weights_from_scores(table["x_mom_6"], 10), 3)
    assert weights.min().min() >= 0 and weights.sum(axis=1).max() <= 1 + 1e-9


def test_model_is_not_promoted_when_it_only_matches_momentum():
    row = {"cagr": 0.1, "sharpe": 0.8, "max_drawdown": 0.2, "deflated_sharpe_vs_spy": 0.4}
    result = {"strategies": {"momentum 12-1": row, "model boosting": row, "SPY": row},
              "information_coefficient": {"model boosting": {"t_stat": 3.0}},
              "calibration": {"brier": 0.25, "brier_no_skill": 0.25}}
    decision = panel_study.promotion_decision(result)
    assert decision["promote"] is False and decision["requires_owner_approval"] is True


# ── screener ───────────────────────────────────────────────────────────────

def _company(**changes):
    row = {"price": 50.0, "dollar_volume": 1e8, "market_cap": 5e9, "assets": 1e9, "equity": 5e8,
           "net_income": 1e8, "altman_z": 5.0, "cash_runway_years": np.nan, "dilution": 0.01,
           "extreme_days": 0, "ret_1m": 0.05}
    row.update(changes)
    return row


@pytest.mark.parametrize("change,reason", [
    ({"price": 2.0}, "price_below_5"), ({"dollar_volume": 1e5}, "illiquid"),
    ({"bankruptcy_8k": 1}, "bankruptcy_filing"), ({"altman_z": 0.2, "net_income": -1.0}, "distress_score"),
    ({"cash_runway_years": 0.4}, "cash_runway_under_1y"), ({"dilution": 0.5}, "dilution_over_20pct"),
    ({"ret_1m": 2.0}, "price_doubled_in_a_month"), ({"market_cap": np.nan}, "small_or_unknown_market_cap"),
])
def test_each_risk_filter_excludes(change, reason):
    assert screener.exclusion_reasons(_company()) == []
    assert reason in screener.exclusion_reasons(_company(**change))


def test_theme_words_and_codes():
    assert "semiconductors" in screener.themes_for(3674, "")
    assert screener.themes_for(7372, "A cybersecurity and artificial intelligence platform") == ["ai", "cyber"]
    assert screener.themes_for(3663, "radio equipment") == []
    assert "space" in screener.themes_for(3663, "satellite operator")


def test_filing_flags_read_8k_items_within_a_year():
    recent = {"form": ["8-K", "8-K", "S-3", "8-K"],
              "filingDate": ["2026-11-01", "2026-10-20", "2026-09-01", "2024-01-01"],
              "items": ["1.01,9.01", "3.02", "", "1.03"]}
    flags = sec_data.filing_flags(recent, date(2026, 11, 29))
    assert flags["material_contracts_90d"] == 1 and flags["unregistered_share_sales"] == 1
    assert flags["offering_filings"] == 1 and flags["bankruptcy_8k"] == 0


def test_calendar_periods_walk_backwards():
    assert sec_data.calendar_periods(date(2026, 2, 1), True, 2) == ["CY2025Q4I", "CY2025Q3I"]


def test_unknown_fundamentals_rank_in_the_middle_not_on_top():
    table = pd.DataFrame([_company(ticker=t, volatility=0.3, max_drawdown_1y=0.2, ret_12_1=m, ret_6m=m,
                                   from_high=-0.1, revenue_growth=np.nan, quarter_growth=np.nan,
                                   margin_change=np.nan, return_on_assets=np.nan, operating_margin=np.nan,
                                   cash_flow_margin=np.nan, price_to_sales=np.nan, debt_to_assets=np.nan)
                          for t, m in (("A", 0.5), ("B", 0.1))])
    ranked = screener.rank(table)
    assert ranked.iloc[0]["ticker"] == "A" and (ranked["score_growth"] == 0.5).all()


# ── memory ─────────────────────────────────────────────────────────────────

def test_memory_scores_predictions_only_after_the_horizon(tmp_path):
    days = pd.bdate_range("2026-01-05", periods=40)
    closes = pd.DataFrame({"SPY": np.linspace(100, 110, 40), "AAA": np.linspace(50, 70, 40)}, index=days)
    ranking = pd.DataFrame([{"ticker": "AAA", "price": 50.0, "reward_to_risk": 1.0, "rank": 1}])
    assert memory.record(tmp_path, ranking, "2026-01-05", 100.0) == 1
    assert memory.record(tmp_path, ranking, "2026-01-05", 100.0) == 0
    assert memory.resolve(tmp_path, closes) == 1          # only the 21-day horizon has passed
    assert memory.resolve(tmp_path, closes) == 0
    card = memory.scorecard(tmp_path)
    assert card["horizons"]["21"]["hit_rate_vs_spy"] == 1.0


def test_weights_do_not_move_without_a_year_of_evidence():
    card = {"horizons": {"63": {"months": 5, "signals": {}}}}
    assert memory.propose_weights(card)["change"] is False


def test_weight_proposal_is_shrunk_and_needs_approval():
    signals = {f"score_{k}": {"mean_ic": 0.1 if k == "quality" else -0.1} for k in screener.WEIGHTS}
    proposal = memory.propose_weights({"horizons": {"63": {"months": 14, "signals": signals}}})
    assert proposal["requires_owner_approval"]
    assert proposal["weights"]["quality"] == pytest.approx(0.5 * 0.20 + 0.5)
    assert sum(proposal["weights"].values()) == pytest.approx(1.0)


def test_missed_opportunities_name_the_filter():
    days = pd.bdate_range("2026-01-05", periods=10)
    closes = pd.DataFrame({"WIN": np.linspace(10, 30, 10), "FLAT": np.ones(10)}, index=days)
    universe = pd.DataFrame({"ticker": ["WIN", "FLAT"], "excluded": ["illiquid", ""]})
    result = memory.missed_opportunities(universe, closes, "2026-01-05", top=1)
    assert result["winners"][0]["excluded_by"] == "illiquid"


# ── performance ────────────────────────────────────────────────────────────

def test_equity_marks_take_the_last_reading_of_the_day():
    events = [("2026-11-30T15:00:00", "Portfolio | Net Worth: $91,000 | Cash: $80,000 | Drawdown: 1.0%"),
              ("2026-11-30T20:00:00", "Portfolio | Net Worth: $91,500 | Cash: $80,000 | Drawdown: 0.5%")]
    marks = performance.equity_marks(events)
    assert marks["equity"].iloc[0] == 91_500 and len(marks) == 1


def test_round_trips_are_first_in_first_out():
    fill = lambda side, qty, price, day: {"symbol": "A", "side": side, "qty": qty, "price": price,  # noqa: E731
                                          "transaction_time": f"2026-11-{day:02d}T15:00:00Z"}
    trades = performance.round_trips([fill("buy", 2, 10, 1), fill("buy", 2, 20, 2), fill("sell", 3, 30, 5)])
    assert [(t["qty"], t["entry"]) for t in trades] == [(2, 10), (1, 20)]
    closes = pd.DataFrame({"A": np.linspace(30, 20, 10)}, index=pd.date_range("2026-11-06", periods=10))
    lessons = performance.trade_lessons(trades, closes, horizons=(5,))
    assert lessons["win_rate"] == 1.0 and lessons["price_5d_after_exit"]["mean"] < 0


def test_decay_alarm_fires_when_results_fall_outside_the_test():
    days = pd.bdate_range("2026-01-01", periods=80)
    expected = pd.Series(np.random.default_rng(1).normal(0.0005, 0.008, 1000))
    market = pd.Series(100.0, index=days)
    broken = pd.Series(100 * np.cumprod(np.full(80, 0.996)), index=days)
    healthy = pd.Series(100 * np.cumprod(np.full(80, 1.0005)), index=days)
    assert performance.decay_check(broken, market, expected)["status"] == "BROKEN"
    assert performance.decay_check(healthy, market, expected)["status"] == "OK"
    assert performance.decay_check(healthy.iloc[:10], market.iloc[:10])["status"] == "INSUFFICIENT_DATA"


def test_banks_get_no_theme_and_a_frozen_price_is_excluded():
    assert screener.themes_for(6022, "lends to solar and robotics companies") == []
    assert "price_pinned_possible_takeover" in screener.exclusion_reasons(_company(volatility=0.04))


def test_growth_list_holds_only_growing_small_and_mid_caps():
    ranked = pd.DataFrame({
        "ticker": ["BIG", "SLOW", "FAST", "QUARTER"], "market_cap": [5e10, 1e9, 2e9, 3e9],
        "revenue_growth": [0.5, 0.05, 0.4, np.nan], "quarter_growth": [0.5, 0.0, 0.1, 0.9],
        "score_growth": [0.9, 0.2, 0.6, 0.8], "score_momentum": [0.9, 0.2, 0.6, 0.8]})
    assert screener.growth_candidates(ranked)["ticker"].tolist() == ["QUARTER", "FAST"]


def test_yahoo_monthly_bars_keep_adjusted_and_traded_prices_apart():
    index = pd.date_range("2020-01-01", periods=2, freq="MS")
    columns = pd.MultiIndex.from_product([["AAA"], ["Close", "Adj Close", "Volume"]])
    data = pd.DataFrame([[10.0, 8.0, 100.0], [12.0, 11.0, 200.0]], index=index, columns=columns)
    adjusted, raw = panel.yahoo_bars(data, ["AAA", "MISSING"])
    assert adjusted["close"].tolist() == [8.0, 11.0] and raw["close"].tolist() == [10.0, 12.0]
    assert raw["month"].tolist() == ["2020-01", "2020-02"]


def test_a_single_passing_mention_is_not_a_theme():
    filler = "A snack food company selling biscuits. " * 20
    assert screener.themes_for(2000, filler + "It once sponsored a satellite.") == []
    assert screener.themes_for(2000, filler + "satellite imaging and satellite services") == ["space"]


def test_position_win_rate_counts_only_held_positions():
    months = pd.period_range("2020-01", periods=2, freq="M")
    weights = pd.DataFrame([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]], index=months, columns=["A", "B", "C"])
    forward = pd.DataFrame([[0.1, -0.1, np.nan], [0.2, np.nan, 0.3]], index=months, columns=["A", "B", "C"])
    result = panel_study.profit_factor_by_holding(weights, {"forward": forward})
    assert result["positions"] == 3 and result["position_win_rate"] == pytest.approx(2 / 3)
    assert result["position_profit_factor"] == pytest.approx(3.0)


# ── shadow stop ────────────────────────────────────────────────────────────

def _daily(rows, start="2026-12-01"):
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=pd.bdate_range(start, periods=len(rows)))


_EXIT = {"time": "2026-12-01T15:00:00", "ticker": "AAA", "qty": 10, "high": 100.0, "price": 93.9}


def test_stop_exits_need_a_submitted_sell():
    from discovery import stop_shadow
    line = "TRAILING STOP triggered: AAA dropped 6.1% from high $100.00 \u2192 now $93.90. Selling all."
    events = [("2026-12-01T15:00:00", line), ("2026-12-01T15:00:01", "ORDER SUBMITTED | SELL 10 AAA | id=x"),
              ("2026-12-02T15:00:00", line.replace("AAA", "BBB"))]
    assert stop_shadow.stop_exits(events) == [_EXIT]


@pytest.mark.parametrize("rows,status,price", [
    ([(95, 96, 93, 94), (93, 94, 91, 92)], "stopped", 92.0),            # touches 100 * 0.92
    ([(95, 96, 93, 94), (88, 90, 87, 89)], "stopped", 88.0),            # gap fills at the open
    ([(95, 96, 93, 94), (95, 110, 94, 108), (107, 108, 100, 101)], "stopped", 101.2),  # the high trails up
    ([(95, 96, 93, 94), (95, 99, 94, 98)], "still_held", 98.0),
])
def test_wider_stop_is_replayed_forward_only(rows, status, price):
    from discovery import stop_shadow
    result = stop_shadow.shadow_one(_EXIT, _daily(rows))
    assert result["status"] == status and result["shadow_price"] == pytest.approx(price)
    assert result["difference"] == pytest.approx(10 * (price - 93.9))


def test_bad_quote_exits_are_not_counted_and_history_is_kept_apart():
    from discovery import stop_shadow
    bad = stop_shadow.shadow_one(_EXIT, _daily([(99, 101, 98, 100), (99, 101, 98, 100)]))
    assert bad["status"] == "price_never_traded" and bad["difference"] == 0
    good = stop_shadow.shadow_one(_EXIT, _daily([(95, 96, 93, 94), (95, 99, 94, 98)]))
    old = {**good, "time": "2026-10-01T15:00:00"}
    summary = stop_shadow.summarize([bad, good, old])
    assert summary["forward"]["exits"] == 2 and summary["forward"]["counted"] == 1
    assert summary["history_that_suggested_it"]["difference_usd"] == pytest.approx(41.0)


def test_research_file_parser_reads_only_the_first_monthly_block():
    from discovery import french_study
    header = ",Lo,P2,P3,P4,P5,Hi"
    text = chr(10).join([
        "header words", "", "  Value Weight Returns -- Monthly", header,
        "192701,  -3.32,1,2,3,4,  5.00", "192702,-99.99,1,2,3,4,6", "",
        "  Equal Weighted -- Monthly", header, "192701,9,9,9,9,9,9"])
    table = french_study.parse_monthly(text)
    assert len(table) == 2 and table["Lo"].iloc[0] == pytest.approx(-0.0332)
    assert np.isnan(table["Lo"].iloc[1]) and table["Hi"].iloc[1] == pytest.approx(0.06)


def test_one_bad_symbol_does_not_lose_the_rest_of_the_batch(monkeypatch):
    from urllib.parse import parse_qs, urlparse

    def fake(url):
        symbols = parse_qs(urlparse(url).query)["symbols"][0].split(",")
        if "BAD" in symbols:
            raise ValueError("invalid symbol")
        return {"bars": {s: [{"t": "2020-01-01T00:00:00Z", "c": 1.0, "v": 2.0}] for s in symbols}}

    monkeypatch.setattr(panel, "_get", fake)
    table = panel.monthly_bars(["AAA", "BAD", "CCC", "DDD"], "raw", chunk=4, workers=2)
    assert sorted(table["symbol"]) == ["AAA", "CCC", "DDD"]


def test_delisted_names_that_moved_to_otc_are_kept(monkeypatch):
    listing = {"active": [{"symbol": "LIVE", "exchange": "NYSE", "name": "Live Co"}],
               "inactive": [{"symbol": "GONE", "exchange": "OTC", "name": "Gone Co"},
                            {"symbol": "FUND", "exchange": "ARCA", "name": "Fund"}]}
    monkeypatch.setattr(panel, "_get", lambda url: listing["inactive" if "status=inactive" in url else "active"])
    assert sorted(panel.assets()["symbol"]) == ["GONE", "LIVE"]


def test_period_report_has_no_empty_first_row():
    days = pd.bdate_range("2026-11-02", periods=4)
    equity = pd.Series([100.0, 101.0, 99.0, 102.0], index=days)
    bench = pd.DataFrame({"SPY": [10.0, 10.0, 10.0, 11.0]}, index=days)
    daily = performance.period_report(equity, bench, "D")
    assert len(daily) == 3 and daily["account"].iloc[0] == pytest.approx(0.01)
    weekly = performance.period_report(equity, bench, "W-FRI")
    assert len(weekly) == 1 and weekly["account"].iloc[0] == pytest.approx(0.02)


def test_study_survives_gaps_in_the_data():
    from sklearn.linear_model import Ridge

    built = _synthetic_panel()
    built["dollar_volume"].iloc[30:45, :5] = np.nan      # price known, volume not
    built["close"].iloc[50, 5:8] = np.nan                # a month without a bar
    table = panel_study.long_table(built, panel_study.features(built))
    assert not table[[f"x_{f}" for f in panel_study.FEATURES]].isna().any().any()
    assert len(panel_study.walk_forward_predictions(table, lambda: Ridge()))
