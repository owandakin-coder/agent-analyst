"""The core holding: bought and kept at a fixed share, invisible to the system's rules."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import live_trader
from execution_runtime import clear_execution_runtime_hooks, set_execution_runtime_hooks
from risk_manager import RiskManager
from tests.test_execution_safety import _DummyDataManager, _DummyModel, _DummyVecNorm
from tests.test_protection_integration import FakeAlpaca

TICKERS = ["AAPL", "MSFT", "SPY"]
PRICES = {"AAPL": 100.0, "MSFT": 100.0, "SPY": 100.0}


class Broker:
    """Fills every order at the given price."""

    def __init__(self, cash, positions, open_orders=(), status="FILLED_STUB"):
        self.cash, self.positions = cash, dict(positions)
        self.open_orders, self.status = list(open_orders), status
        self.orders: list[tuple] = []

    def _order(self, side, ticker, shares, price):
        self.orders.append((side, ticker, shares))
        if self.status != "FILLED_STUB":
            return {"status": self.status, "ticker": ticker, "shares": shares}
        return {"status": self.status, "ticker": ticker, "shares": shares, "price": price,
                "filled_qty": shares, "filled_avg_price": price}

    def buy(self, ticker, shares, price):
        return self._order("buy", ticker, shares, price)

    def sell(self, ticker, shares, price):
        return self._order("sell", ticker, shares, price)

    def get_open_orders(self):
        return self.open_orders

    def reconcile_account_state(self):
        return {"cash": self.cash, "equity": self.cash, "buying_power": self.cash,
                "positions": dict(self.positions), "position_details": {}}


@pytest.fixture
def core_on(monkeypatch):
    monkeypatch.setenv("ATZMA_CORE_WEIGHT", "0.5")
    monkeypatch.setattr(live_trader, "CORE_TICKER", "SPY")
    monkeypatch.setattr(live_trader, "CORE_BAND", 0.10)


def make(broker) -> live_trader.LiveTrader:
    trader = live_trader.LiveTrader(model=_DummyModel(), broker=broker, data_manager=_DummyDataManager(),
                                    risk_manager=RiskManager(100_000.0), vec_norm=_DummyVecNorm(),
                                    tickers=TICKERS, initial_capital=100_000.0)
    trader._entry_prices, trader._trailing_highs = {}, {}
    return trader


def rebalance(trader, cash, positions, prices=PRICES):
    equity = cash + sum(q * prices[t] for t, q in positions.items())
    events: list[dict] = []
    cash, may_buy = trader._rebalance_core(prices, cash, positions, equity, events)
    return cash, may_buy, events


def test_core_is_bought_once_to_its_target_and_then_left_alone(core_on):
    broker = Broker(100_000.0, {})
    trader = make(broker)
    positions: dict[str, float] = {}
    cash, may_buy, events = rebalance(trader, 100_000.0, positions)
    assert broker.orders == [("buy", "SPY", 500)]
    assert (cash, positions["SPY"], may_buy) == (50_000.0, 500, True)
    assert events[0]["event_type"] == "core_rebalance"
    for price in (85.0, 100.0, 140.0):       # shares of 46%, 50% and 58%: inside the band
        rebalance(trader, cash, positions, {**PRICES, "SPY": price})
    assert len(broker.orders) == 1


def test_core_is_trimmed_above_the_band_even_while_buys_are_blocked(core_on):
    broker = Broker(20_000.0, {"SPY": 800})
    trader = make(broker)
    trader._entry_blocks = ("owner_pause",)
    cash, may_buy, _ = rebalance(trader, 20_000.0, {"SPY": 800})
    assert broker.orders == [("sell", "SPY", 300)]
    assert cash == 50_000.0 and may_buy


@pytest.mark.parametrize("blocks", [("owner_pause",), ("daily_loss_limit",), ("drawdown_halt",),
                                    ("stale_quotes",)])
def test_blocked_buys_also_block_the_core(core_on, blocks):
    broker = Broker(100_000.0, {})
    trader = make(broker)
    trader._entry_blocks = blocks
    _, may_buy, events = rebalance(trader, 100_000.0, {})
    assert broker.orders == [] and events == [] and may_buy is False


@pytest.mark.parametrize("setup", ["unreliable", "pending", "no_cash"])
def test_unfunded_core_without_an_order_keeps_the_system_from_spending_its_cash(core_on, setup):
    pending = [SimpleNamespace(symbol="SPY", client_order_id="x")] if setup == "pending" else []
    broker = Broker(100.0 if setup == "no_cash" else 100_000.0, {}, open_orders=pending)
    trader = make(broker)
    if setup == "unreliable":
        trader._unreliable_tickers = {"SPY"}
    positions = {"AAPL": 999.0} if setup == "no_cash" else {}
    _, may_buy, _ = rebalance(trader, broker.cash, positions)
    assert broker.orders == [] and may_buy is False


def test_unconfirmed_core_buy_stops_system_buys(core_on):
    broker = Broker(100_000.0, {}, status="SUBMITTED")
    _, may_buy, _ = rebalance(make(broker), 100_000.0, {})
    assert broker.orders == [("buy", "SPY", 500)] and may_buy is False


def test_core_buy_never_uses_the_cash_buffer_or_margin(core_on):
    broker = Broker(30_000.0, {"AAPL": 700})
    trader = make(broker)
    cash, _, _ = rebalance(trader, 30_000.0, {"AAPL": 700})
    assert cash >= 100_000.0 * live_trader.CASH_BUFFER_PCT
    assert broker.orders == [("buy", "SPY", 250)]


def test_trailing_stop_and_exposure_reduction_never_touch_the_core(core_on, monkeypatch):
    monkeypatch.setattr(live_trader, "AUTO_DELEVERAGE", True)
    broker = Broker(0.0, {"SPY": 900, "AAPL": 100})
    trader = make(broker)
    trader._entry_prices = {"SPY": 200.0, "AAPL": 100.0}
    trader._trailing_highs = {"SPY": 200.0, "AAPL": 130.0}
    positions = {"SPY": 900.0, "AAPL": 100.0}
    trader._run_protective_exits(PRICES, 0.0, positions, [])
    # AAPL fell 23% from its high and is sold; SPY fell 50% and is held.
    assert broker.orders == [("sell", "AAPL", 100)]
    assert positions["SPY"] == 900.0


def test_exposure_is_measured_on_the_system_part_only(core_on, monkeypatch):
    monkeypatch.setattr(live_trader, "AUTO_DELEVERAGE", True)
    # System part: $20k cash + $20k stock = 50% invested, although 90%+ of the account is stock.
    broker = Broker(20_000.0, {"SPY": 2_000, "AAPL": 200})
    trader = make(broker)
    trader._run_protective_exits(PRICES, 20_000.0, {"SPY": 2_000.0, "AAPL": 200.0}, [])
    assert broker.orders == []


def test_execution_ignores_signals_on_the_core_and_sizes_on_the_system_part(core_on):
    broker = Broker(50_000.0, {"SPY": 500})
    trader = make(broker)
    trader._execute_actions(np.array([0.9, 0.0, -1.0]), PRICES, 50_000.0, {"SPY": 500.0}, 50_000.0)
    assert [o[:2] for o in broker.orders] == [("buy", "AAPL")]
    spent = broker.orders[0][2] * 100.0
    assert spent <= 50_000.0 * live_trader.MAX_SINGLE_ORDER_NOTIONAL_PCT


def test_core_does_not_take_a_position_slot(core_on):
    trader = make(Broker(0.0, {}))
    assert trader._active_positions_count({"SPY": 500.0, "AAPL": 1.0}) == 1


def test_trend_signal_never_proposes_the_core(core_on, monkeypatch):
    monkeypatch.setattr(live_trader, "SIGNAL_SOURCE", "trend")
    monkeypatch.setattr(live_trader, "MAX_POSITIONS", 1)
    rising = pd.DataFrame({"close": np.linspace(50.0, 100.0, 260)})
    steep = pd.DataFrame({"close": np.linspace(10.0, 100.0, 260)})
    trader = make(Broker(0.0, {}))
    action = trader._apply_signal_source(np.zeros(3), {"AAPL": rising, "SPY": steep}, {"SPY": 500.0})
    assert action[0] > 0 and action[2] == 0.0


def test_core_open_loss_does_not_trip_the_open_loss_breaker(core_on):
    trader = make(Broker(0.0, {}))
    snapshot = {"last_equity": 100_000.0, "position_details": {"SPY": {"unrealized_pl": -9_000.0}}}
    assert trader._enforce_daily_loss_limits(snapshot, 100_000.0) is False
    snapshot["position_details"] = {"AAPL": {"unrealized_pl": -9_000.0}}
    assert trader._enforce_daily_loss_limits(snapshot, 100_000.0) is True
    # A bad day of the whole account still counts, whatever caused it.
    snapshot["position_details"] = {}
    assert trader._enforce_daily_loss_limits(snapshot, 90_000.0) is True


def test_core_gets_no_broker_backstop_stop(core_on, monkeypatch):
    monkeypatch.setattr(live_trader, "BROKER_STOPS", True)
    broker = Broker(0.0, {})
    seen: list[dict] = []
    broker.sync_protective_stops = lambda positions, pct: seen.append(positions)
    make(broker)._sync_broker_stops({"SPY": 500.0, "AAPL": 10.0})
    assert seen == [{"AAPL": 10.0}]


def test_core_disabled_keeps_the_old_behaviour():
    trader = make(Broker(100_000.0, {}))
    assert trader._core() is None
    assert trader._portfolio_market_value(PRICES, {"SPY": 5.0}) == 500.0


def test_shipped_config_holds_half_the_account_in_a_traded_ticker(monkeypatch):
    from config_loader import CFG
    assert CFG.live_core_ticker in CFG.tickers
    assert CFG.live_core_weight == 0.5
    assert 0 < CFG.live_core_band < CFG.live_core_weight


def test_whole_cycle_buys_the_core_through_the_real_broker_adapter(core_on, monkeypatch, tmp_path):
    import broker_api

    for name, value in (("LOG_FILE", tmp_path / "o.log"), ("TRADES_CSV", tmp_path / "t.csv"),
                        ("SUBMITTED_ORDERS_FILE", tmp_path / "s.json")):
        monkeypatch.setattr(broker_api, name, str(value))
    monkeypatch.setenv("ALPACA_API_KEY", "FAKE")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "FAKE")
    monkeypatch.setattr(live_trader, "load_control_state", lambda: {})
    monkeypatch.setattr(live_trader, "can_trade", lambda _: (True, None))
    monkeypatch.setattr(live_trader, "write_last_decision", lambda _: None)
    fake = FakeAlpaca({})
    prepared: list[dict] = []
    set_execution_runtime_hooks(order_prepare_hook=lambda p: prepared.append(p) or {},
                                order_update_hook=lambda _: None)
    try:
        with patch("broker_api.TradingClient", return_value=fake), patch("broker_api.StockHistoricalDataClient"):
            broker = broker_api.AlpacaBrokerAPI(paper=True, auto_approve=True)
        trader = make(broker)
        snapshot = broker.reconcile_account_state()
        events: list[dict] = []
        cash, may_buy = trader._rebalance_core(PRICES, snapshot["cash"], dict(snapshot["positions"]),
                                               snapshot["equity"], events)
        assert fake.log == [("market", "buy", "SPY", 500)]
        assert [(p["side"], p["ticker"]) for p in prepared] == [("BUY", "SPY")]
        assert may_buy and cash == 50_000.0
        # The next cycle sees the broker's holding and sends nothing more.
        snapshot = broker.reconcile_account_state()
        trader._rebalance_core(PRICES, snapshot["cash"], dict(snapshot["positions"]), snapshot["equity"], events)
        assert len(fake.log) == 1
    finally:
        clear_execution_runtime_hooks()
