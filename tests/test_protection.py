"""Protective sells must survive every pause and breaker; buys must not."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from tests.test_execution_safety import _make_trader

TICKERS = ["AAPL", "MSFT", "GOOGL"]


def _setup(monkeypatch, multi_featured, *, control=(True, None), equity=100_000.0, quote_age=0, stale=()):
    """A trader holding 10 AAPL that is 20% under its high: the stop must sell it."""
    import live_trader

    trader = _make_trader(monkeypatch, multi_featured)
    broker = trader.broker
    broker.set_cash(equity)
    broker.positions = {"AAPL": 10.0}
    trader._entry_prices = {"AAPL": 100.0}
    trader._trailing_highs = {"AAPL": 125.0}
    # The history clamp would otherwise lower the stored high to the fixture's range.
    monkeypatch.setattr(trader, "_clamp_trailing_highs", lambda *a: None)
    monkeypatch.setattr(live_trader, "load_control_state", lambda: {})
    monkeypatch.setattr(live_trader, "can_trade", lambda _state: control)
    monkeypatch.setenv("ATZMA_REQUIRE_FRESH_QUOTES", "1")
    now = datetime.now(timezone.utc)

    def quotes(tickers):
        return {t: {"price": 100.0, "reliable": True,
                    "timestamp": (now - timedelta(seconds=600 if t in stale else quote_age)).isoformat()}
                for t in tickers}

    monkeypatch.setattr(broker, "get_latest_prices", lambda tickers: {t: 100.0 for t in tickers})
    monkeypatch.setattr(broker, "get_latest_quotes_info", quotes)
    monkeypatch.setattr(trader, "_build_observation", lambda *a, **k: np.zeros((30, 4), dtype=np.float32))
    buy = MagicMock(wraps=broker.buy)
    sell = MagicMock(wraps=broker.sell)
    monkeypatch.setattr(broker, "buy", buy)
    monkeypatch.setattr(broker, "sell", sell)
    # A decision that wants to buy the other two names.
    monkeypatch.setattr(trader, "_apply_signal_source", lambda *a: np.array([0.0, 0.6, 0.6]))
    bundle = SimpleNamespace(final_action_vector=lambda t: np.array([0.0, 0.6, 0.6]), top_summary=lambda: "",
                             regime="x", strategy_mode="x", decisions=[])
    monkeypatch.setattr(trader._multi_agent, "evaluate", lambda **k: bundle)
    monkeypatch.setattr(live_trader, "evaluate_shadows", lambda *a: ({}, []))
    monkeypatch.setattr("model_registry.shadow_predictions", lambda *a: {})
    return trader, buy, sell


def _sold(sell):
    return [(c.args[0], c.args[1]) for c in sell.call_args_list]


def test_control_case_buys_and_sells(monkeypatch, multi_featured):
    trader, buy, sell = _setup(monkeypatch, multi_featured)
    trader.run_once()
    assert _sold(sell) == [("AAPL", 10)] and buy.call_count == 2


@pytest.mark.parametrize("block", ["owner_pause", "control_paused", "server", "daily_loss", "halt"])
def test_every_block_keeps_the_stop_and_refuses_buys(monkeypatch, multi_featured, block):
    kwargs = {"control": (False, "paused")} if block == "control_paused" else {}
    trader, buy, sell = _setup(monkeypatch, multi_featured, **kwargs)
    if block == "owner_pause":
        monkeypatch.setenv("ATZMA_ENTRIES_PAUSED", "1")
    if block == "server":
        monkeypatch.setenv("ATZMA_ENTRIES_BLOCKED", "daily_loss_reset_required")
    if block == "daily_loss":
        monkeypatch.setattr(trader, "_enforce_daily_loss_limits", lambda *a: True)
    if block == "halt":
        trader.risk_manager.peak_value = trader._peak_net_worth = 200_000.0
    result = trader.run_once()
    assert _sold(sell) == [("AAPL", 10)]
    buy.assert_not_called()
    assert result["entry_blocks"]
    assert result["broker_orders"][0]["event_type"] == "trailing_stop_exit"


@pytest.mark.parametrize("control", [(False, "emergency_stop"), (False, "control_plane_unavailable")])
def test_emergency_stop_still_sends_nothing(monkeypatch, multi_featured, control):
    trader, buy, sell = _setup(monkeypatch, multi_featured, control=control)
    assert trader.run_once() is None
    sell.assert_not_called()
    buy.assert_not_called()


def test_missing_market_history_does_not_disable_the_stop(monkeypatch, multi_featured):
    trader, buy, sell = _setup(monkeypatch, multi_featured)
    monkeypatch.setattr(trader, "_fetch_fresh_data", lambda: (_ for _ in ()).throw(ValueError("yf down")))
    result = trader.run_once()
    assert _sold(sell) == [("AAPL", 10)]
    buy.assert_not_called()
    assert "market_data_unavailable" in result["entry_blocks"]


def test_failing_decision_step_happens_after_the_stop(monkeypatch, multi_featured):
    trader, _, sell = _setup(monkeypatch, multi_featured)
    monkeypatch.setattr(trader, "_build_observation", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("model")))
    with pytest.raises(RuntimeError):
        trader.run_once()
    assert _sold(sell) == [("AAPL", 10)]


def test_stale_quote_of_another_ticker_does_not_block_the_stop(monkeypatch, multi_featured):
    trader, buy, sell = _setup(monkeypatch, multi_featured, stale=("MSFT",))
    trader.run_once()
    assert _sold(sell) == [("AAPL", 10)]
    buy.assert_not_called()


def test_stale_quote_of_the_held_ticker_sends_nothing(monkeypatch, multi_featured):
    trader, buy, sell = _setup(monkeypatch, multi_featured, stale=("AAPL",))
    assert trader.run_once() is None
    sell.assert_not_called()
    buy.assert_not_called()


def _plain_trader():
    from tests.test_live_trader_execution import _build_trader
    trader = _build_trader()
    trader._entry_prices = {t: 100.0 for t in TICKERS}
    trader._trailing_highs = {t: 130.0 for t in TICKERS}
    return trader


def test_one_unconfirmed_stop_does_not_hold_back_the_others():
    trader = _plain_trader()
    trader.broker.sell = MagicMock(return_value={"status": "accepted", "shares": 5})
    trader.broker.buy = MagicMock()
    held = {t: 5.0 for t in TICKERS}
    trader._execute_actions(np.ones(3), {t: 100.0 for t in TICKERS}, 100_000.0, held)
    assert [c.args[0] for c in trader.broker.sell.call_args_list] == TICKERS
    trader.broker.buy.assert_not_called()


def test_working_order_blocks_only_its_own_ticker_and_all_buys():
    trader = _plain_trader()
    trader.broker.get_open_orders = MagicMock(return_value=[{"symbol": "AAPL", "client_order_id": "x"}])
    trader.broker.sell = MagicMock(return_value={"status": "accepted", "shares": 5})
    trader.broker.buy = MagicMock()
    trader._execute_actions(np.ones(3), {t: 100.0 for t in TICKERS}, 100_000.0, {t: 5.0 for t in TICKERS})
    assert [c.args[0] for c in trader.broker.sell.call_args_list] == ["MSFT", "GOOGL"]
    trader.broker.buy.assert_not_called()


def test_backstop_stop_order_is_not_a_pending_instruction():
    trader = _plain_trader()
    trader.broker.get_open_orders = MagicMock(
        return_value=[{"symbol": "AAPL", "client_order_id": "ATZMA-STOP-AAPL-1"}])
    assert trader._pending_order_symbols() == (set(), False)


def test_unreadable_open_orders_block_buys_but_not_stops():
    trader = _plain_trader()
    trader.broker.get_open_orders = MagicMock(side_effect=ConnectionError("down"))
    trader.broker.sell = MagicMock(return_value={"status": "accepted", "shares": 5})
    trader.broker.buy = MagicMock()
    trader._execute_actions(np.ones(3), {t: 100.0 for t in TICKERS}, 100_000.0, {"AAPL": 5.0})
    assert trader.broker.sell.call_count == 1
    trader.broker.buy.assert_not_called()


def test_pause_during_inference_still_lets_a_sell_through(monkeypatch):
    trader = _plain_trader()
    trader.broker.sell = MagicMock(return_value={"status": "accepted", "shares": 1})
    trader._execution_quotes = {}
    monkeypatch.setenv("ATZMA_REQUIRE_FRESH_QUOTES", "0")
    monkeypatch.setattr("live_trader.load_control_state", lambda: {})
    monkeypatch.setattr("live_trader.can_trade", lambda _: (False, "paused"))
    assert trader._place_order("sell", "AAPL", 1, 100)["status"] == "accepted"


def test_alert_is_sent_once_a_day_only_after_delivery(monkeypatch):
    trader = _plain_trader()
    delivered = iter([False, True, True])
    sent = []
    monkeypatch.setattr("live_trader.send_operator_alert", lambda msg, markdown=True: sent.append(msg) or next(delivered))
    assert [trader._alert("k", "m") for _ in range(4)] == [False, True, False, False]
    assert len(sent) == 2


def test_alert_days_survive_a_worker_restart():
    import risk_state
    trader = _plain_trader()
    trader._alert_days = {"daily_summary": "2026-11-30"}
    state = risk_state.snapshot(trader)
    other = _plain_trader()
    risk_state.restore(other, state)
    assert other._alert_days == {"daily_summary": "2026-11-30"}


def test_shipped_config_buys_resumed_by_the_owner_and_backstop_stops_off():
    from config_loader import CFG
    assert CFG.live_entries_paused is False
    assert CFG.live_broker_stops is False


# ── broker adapter: backstop stops and fills ────────────────────────────────

def _order(symbol, qty, cid, order_id="o1"):
    return SimpleNamespace(symbol=symbol, qty=qty, client_order_id=cid, id=order_id)


def test_backstop_sync_places_missing_and_removes_orphaned(broker):
    broker.get_open_orders = MagicMock(return_value=[_order("OLD", 3, "ATZMA-STOP-OLD-1", "old")])
    changes = broker.sync_protective_stops({"AAPL": 10.0}, 0.08)
    assert {(c["action"], c["ticker"]) for c in changes} == {("cancel", "OLD"), ("place", "AAPL")}
    request = broker._trading.submit_order.call_args.args[0]
    assert request.trail_percent == 8.0 and request.qty == 10
    assert request.client_order_id.startswith("ATZMA-STOP-AAPL-")
    assert str(request.time_in_force).lower().endswith("gtc")


def test_backstop_sync_keeps_a_matching_stop_and_switch_off_removes_it(broker):
    stop = _order("AAPL", 10, "ATZMA-STOP-AAPL-1")
    broker.get_open_orders = MagicMock(return_value=[stop])
    assert broker.sync_protective_stops({"AAPL": 10.0}, 0.08) == []
    assert broker.sync_protective_stops({"AAPL": 10.0}, None) == [{"action": "cancel", "ticker": "AAPL"}]


def test_sell_waits_until_the_backstop_stop_is_cancelled(broker):
    stop = _order("AAPL", 10, "ATZMA-STOP-AAPL-1")
    broker.get_open_orders = MagicMock(side_effect=[[stop], []])
    assert broker._cancel_protective_stops("AAPL") is True
    broker._trading.cancel_order_by_id.assert_called_once_with("o1")
    broker.get_open_orders = MagicMock(return_value=[stop])
    assert broker._cancel_protective_stops("AAPL") is False


def test_fill_report_replaces_the_acknowledgement(broker, monkeypatch):
    monkeypatch.setenv("ATZMA_FILL_WAIT_SECONDS", "5")
    broker.find_order_by_client_order_id = MagicMock(
        return_value=SimpleNamespace(status="OrderStatus.FILLED", filled_qty=4, filled_avg_price=101.0))
    updates = []
    monkeypatch.setattr("broker_api.update_order", updates.append)
    result = broker._await_fill({"status": "accepted", "client_order_id": "c", "side": "BUY",
                                 "ticker": "AAPL", "shares": 4}, 100.0)
    assert result["status"] == "filled" and result["filled_avg_price"] == 101.0
    assert result["slippage_bps"] == 100.0
    assert updates[0]["status"] == "filled"


# ── VIX ─────────────────────────────────────────────────────────────────────

def test_cboe_file_is_parsed_and_bad_rows_ignored():
    from alternative_data import parse_cboe_vix
    text = "DATE,OPEN,HIGH,LOW,CLOSE\n11/25/2026,28.1,34.9,27.4,28.29\nbad,row\n11/27/2026,24.8,27.5,23.8,23.81"
    assert parse_cboe_vix(text) == {date(2026, 11, 25): 28.29, date(2026, 11, 27): 23.81}


def test_vix_reconciliation_prefers_agreement_and_is_cautious_on_conflict():
    from alternative_data import reconcile_vix
    d1, d2 = date(2026, 11, 26), date(2026, 11, 27)
    value, check = reconcile_vix({d1: 26.8, d2: 23.8}, {d1: 26.8}, 0.05)
    assert value == 23.8 and check["status"] == "verified"
    value, check = reconcile_vix({d2: 15.0}, {d2: 35.0}, 0.05)
    assert value == 35.0 and check["status"] == "mismatch"
    assert reconcile_vix({}, {d1: 26.8}, 0.05)[0] == 26.8
    assert reconcile_vix({d2: 23.8}, None, 0.05)[1]["status"] == "unverified"
    assert reconcile_vix(None, None, 0.05)[0] is None


def test_old_vix_data_is_not_used(monkeypatch):
    from alternative_data import AlternativeDataFetcher
    fetcher = AlternativeDataFetcher()
    old = {date.today() - timedelta(days=30): 12.0}
    monkeypatch.setattr(fetcher, "_vix_from_yahoo", lambda: old)
    monkeypatch.setattr(fetcher, "_vix_from_cboe", lambda: old)
    assert fetcher.fetch_vix_raw() is None


# ── notifications ───────────────────────────────────────────────────────────

def test_telegram_retries_without_markdown_and_never_logs_the_token(monkeypatch, caplog):
    import urllib.error
    import notifications
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "secret-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    calls = []

    def fake(url, data, timeout):
        calls.append(data)
        if b"parse_mode" in data:
            raise urllib.error.HTTPError(url, 400, "bad markdown", {}, None)

    monkeypatch.setattr(notifications.urllib.request, "urlopen", fake)
    with caplog.at_level("WARNING"):
        assert notifications.send_operator_alert("daily_loss_limit") is True
    assert len(calls) == 2 and "secret-token" not in caplog.text


@pytest.mark.parametrize("status,allowed", [("canceled", True), ("filled", True), ("accepted", False), ("new", False)])
def test_a_finished_sell_does_not_block_the_next_protective_sell(broker, status, allowed):
    base = broker._client_order_id_from_key(broker._order_key("AAPL", "sell", 10))
    earlier = SimpleNamespace(symbol="AAPL", side="sell", qty="10", client_order_id=base,
                              status=status, submitted_at=datetime.now(timezone.utc), id="e1")
    broker._trading.get_orders.return_value = [earlier]
    retry = broker._retry_id_for_finished_sell("AAPL", 10, base)
    assert (retry == f"{base}-R1") if allowed else (retry is None)


# ── broker fill records ─────────────────────────────────────────────────────

def test_fill_history_is_logged_once_a_day_with_a_one_time_backfill(caplog):
    trader = _plain_trader()
    asked = []
    trader.broker.get_fill_activities = lambda after: asked.append(after) or [
        {"id": "1", "order_id": "o", "symbol": "AAPL", "side": "sell", "qty": "2", "price": "101.5"}]
    with caplog.at_level("INFO"):
        trader._log_broker_fills()
        trader._log_broker_fills()
        trader._alert_days["fills_logged"] = "2000-01-01"
        trader._log_broker_fills()
    assert asked[0] == "2026-01-01" and len(asked) == 2 and asked[1] > "2026-01-01"
    assert sum("BROKER FILL |" in r.message for r in caplog.records) == 2


def test_fill_pages_are_followed(broker):
    first = [{"id": str(i)} for i in range(100)]
    broker._trading.get.side_effect = [first, [{"id": "100"}]]
    assert len(broker.get_fill_activities("2026-01-01")) == 101
    assert broker._trading.get.call_args.args[1]["page_token"] == "99"


def test_reconciliation_reports_price_gaps_and_missing_records():
    from scripts.reconcile_fills import reconcile
    order = "11111111-2222-3333-4444-555555555555"
    events = [
        ("2026-11-30T15:00:00", "Action 0.600 -> BUY 4 AAPL @ $100.00"),
        ("2026-11-30T15:00:01", f"ORDER SUBMITTED | BUY 4 AAPL | id={order} status=x"),
        ("2026-11-30T15:00:02", 'BROKER FILL | {"id": "a", "order_id": "%s", "qty": "1", "price": "100.5"}' % order),
        ("2026-11-30T15:00:03", 'BROKER FILL | {"id": "b", "order_id": "%s", "qty": "3", "price": "101.5"}' % order),
        ("2026-11-30T16:00:00", 'BROKER FILL | {"id": "c", "order_id": "zz", "symbol": "MSFT", "side": "sell", '
                                '"qty": "1", "price": "10", "transaction_time": "2026-11-30T16:00:00"}'),
        ("2026-11-30T17:00:00", "ORDER SUBMITTED | SELL 2 JPM | id=99999999-0000-0000-0000-000000000000 status=x"),
    ]
    rows = {r["ticker"]: r for r in reconcile(events)}
    assert rows["AAPL"]["fill_price"] == 101.25 and rows["AAPL"]["slippage_bps"] == 125.0
    assert rows["AAPL"]["status"] == "matched"
    assert rows["MSFT"]["status"] == "broker_fill_not_logged"
    assert rows["JPM"]["status"] == "logged_but_no_broker_fill"


def test_reconciliation_reads_the_price_of_a_real_stop_log_line():
    from scripts.reconcile_fills import reconcile
    order = "11111111-2222-3333-4444-555555555555"
    events = [("2026-11-30T15:00:00", "TRAILING STOP triggered: JNJ dropped 6.1% from high $116.30 "
                                      "→ now $109.29. Selling all."),
              ("2026-11-30T15:00:01", f"ORDER SUBMITTED | SELL 4 JNJ | id={order} status=x")]
    assert reconcile(events)[0]["decision_price"] == 109.29


def test_log_download_keeps_the_reserved_api_allowance(monkeypatch):
    from scripts import archive_logs as a

    slept = []
    monkeypatch.setattr(a, "_sleep_until", slept.append)
    monkeypatch.setattr(a, "RESERVE", [600])
    a._QUOTA.clear()
    # Only the redirect carries the numbers; the storage response has none.
    a._note_quota({"x-ratelimit-remaining": "900", "x-ratelimit-reset": "1"})
    a._note_quota({})
    a._keep_reserve()
    assert slept == []
    a._note_quota({"x-ratelimit-remaining": "599", "x-ratelimit-reset": "123"})
    a._note_quota({})
    a._keep_reserve()
    a._keep_reserve()
    assert slept == ["123"]
