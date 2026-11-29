"""A whole cycle through the real Alpaca adapter against an in-memory broker.

Only the HTTP clients are fake: order keys, duplicate checks, backstop stops,
fill polling, server order hooks and the trader's own gates all run for real.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from execution_runtime import clear_execution_runtime_hooks, set_execution_runtime_hooks
from tests.test_execution_safety import _DummyDataManager, _DummyModel, _DummyVecNorm

TICKERS = ["AAPL", "MSFT", "GOOGL"]


class FakeAlpaca:
    """Market orders fill at once; trailing stops stay open and hold their shares."""

    def __init__(self, positions: dict[str, int], price: float = 100.0):
        self.positions = dict(positions)
        self.price = price
        self.cash = 100_000.0
        self.orders: list[SimpleNamespace] = []
        self.log: list[tuple] = []

    # account
    def get_account(self):
        equity = self.cash + sum(self.positions.values()) * self.price
        return SimpleNamespace(cash=self.cash, equity=equity, last_equity=equity, buying_power=self.cash,
                               portfolio_value=equity, status="ACTIVE")

    def get_all_positions(self):
        return [SimpleNamespace(symbol=s, qty=str(q), avg_entry_price=100.0, market_value=q * self.price,
                                unrealized_pl=0.0, unrealized_plpc=0.0, side="long")
                for s, q in self.positions.items() if q]

    # orders
    def get_orders(self, filter=None):
        status = str(getattr(filter, "status", "")).lower()
        return [o for o in self.orders if "open" not in status or o.status == "new"]

    def submit_order(self, request):
        side = str(request.side).split(".")[-1].lower()
        symbol, qty = request.symbol, int(request.qty)
        trailing = getattr(request, "trail_percent", None) is not None
        held = sum(int(o.qty) for o in self.orders if o.symbol == symbol and o.status == "new" and o.side == "sell")
        if side == "sell" and qty > self.positions.get(symbol, 0) - held:
            raise RuntimeError("insufficient qty available")
        order = SimpleNamespace(id=f"id-{len(self.orders)}", client_order_id=request.client_order_id,
                                symbol=symbol, side=side, qty=str(qty), status="new" if trailing else "filled",
                                filled_qty=0 if trailing else qty, filled_avg_price=0 if trailing else self.price,
                                submitted_at=datetime.now(timezone.utc))
        if not trailing:
            self.positions[symbol] = self.positions.get(symbol, 0) + (qty if side == "buy" else -qty)
            self.cash += (-qty if side == "buy" else qty) * self.price
        self.orders.append(order)
        self.log.append(("trail" if trailing else "market", side, symbol, qty))
        return order

    def cancel_order_by_id(self, order_id):
        for order in self.orders:
            if order.id == order_id:
                order.status = "canceled"
                self.log.append(("cancel", order.side, order.symbol, int(order.qty)))

    def get_order_by_client_id(self, client_order_id):
        return next(o for o in self.orders if o.client_order_id == client_order_id)

    def get_clock(self):
        return SimpleNamespace(is_open=True, next_open=None)

    def get(self, path, params=None):
        return []


@pytest.fixture
def world(monkeypatch, tmp_path, multi_featured):
    import broker_api
    import live_trader
    from risk_manager import RiskManager

    for name, value in (("LOG_FILE", tmp_path / "o.log"), ("TRADES_CSV", tmp_path / "t.csv"),
                        ("SUBMITTED_ORDERS_FILE", tmp_path / "s.json")):
        monkeypatch.setattr(broker_api, name, str(value))
    monkeypatch.setenv("ALPACA_API_KEY", "FAKE")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "FAKE")
    monkeypatch.setenv("ATZMA_REQUIRE_FRESH_QUOTES", "1")
    monkeypatch.setattr(live_trader, "BROKER_STOPS", True)
    monkeypatch.setattr(live_trader, "load_control_state", lambda: {})
    monkeypatch.setattr(live_trader, "can_trade", lambda _: (True, None))
    monkeypatch.setattr(live_trader, "write_last_decision", lambda _: None)
    fake = FakeAlpaca({"AAPL": 10, "MSFT": 5})
    # A backstop stop from an earlier cycle holds the AAPL shares.
    fake.orders.append(SimpleNamespace(id="stop-1", client_order_id="ATZMA-STOP-AAPL-1", symbol="AAPL",
                                       side="sell", qty="10", status="new", filled_qty=0, filled_avg_price=0,
                                       submitted_at=datetime.now(timezone.utc)))
    prepared: list[dict] = []
    updates: list[dict] = []
    set_execution_runtime_hooks(order_prepare_hook=lambda p: prepared.append(p) or {},
                                order_update_hook=updates.append)
    with patch("broker_api.TradingClient", return_value=fake), patch("broker_api.StockHistoricalDataClient"):
        broker = broker_api.AlpacaBrokerAPI(paper=True, auto_approve=True)

    def quotes(tickers):
        now = datetime.now(timezone.utc).isoformat()
        return {t: {"price": 100.0, "timestamp": now, "reliable": True} for t in tickers}

    monkeypatch.setattr(broker, "get_latest_prices", lambda tickers: {t: 100.0 for t in tickers})
    monkeypatch.setattr(broker, "get_latest_quotes_info", quotes)
    trader = live_trader.LiveTrader(model=_DummyModel(), broker=broker, data_manager=_DummyDataManager(),
                                    risk_manager=RiskManager(100_000.0), vec_norm=_DummyVecNorm(),
                                    tickers=TICKERS, initial_capital=101_500.0)
    trader._entry_prices = {"AAPL": 100.0, "MSFT": 100.0}
    trader._trailing_highs = {"AAPL": 125.0, "MSFT": 101.0}
    monkeypatch.setattr(trader, "_clamp_trailing_highs", lambda *a: None)
    monkeypatch.setattr(trader, "_fetch_fresh_data", lambda: {})    # history outage
    monkeypatch.setattr(trader._alt_fetcher, "fetch_all", lambda: {})
    yield SimpleNamespace(trader=trader, fake=fake, prepared=prepared, updates=updates)
    clear_execution_runtime_hooks()


def test_paused_cycle_cancels_the_stop_sells_and_protects_the_rest(world, monkeypatch):
    monkeypatch.setenv("ATZMA_ENTRIES_PAUSED", "1")
    result = world.trader.run_once()

    # The fallen AAPL position is sold at the fill price; MSFT stays and gets a stop.
    assert world.fake.log == [("cancel", "sell", "AAPL", 10), ("market", "sell", "AAPL", 10),
                              ("trail", "sell", "MSFT", 5)]
    assert world.fake.positions == {"AAPL": 0, "MSFT": 5}
    assert result["broker_orders"][0]["filled_avg_price"] == 100.0
    assert [p["side"] for p in world.prepared] == ["SELL"]
    assert world.updates[-1]["status"] == "filled"
    assert "AAPL" not in world.trader._trailing_highs
    assert "owner_pause" in result["entry_blocks"]


def test_a_second_cycle_places_no_duplicate_orders(world, monkeypatch):
    monkeypatch.setenv("ATZMA_ENTRIES_PAUSED", "1")
    world.trader.run_once()
    before = list(world.fake.log)
    world.trader.run_once()
    assert world.fake.log == before


def test_server_refusing_the_order_record_stops_it_before_the_broker(world, monkeypatch):
    def refuse(payload):
        raise RuntimeError("409 Entries are blocked")

    set_execution_runtime_hooks(order_prepare_hook=refuse)
    with pytest.raises(RuntimeError, match="Entries are blocked"):
        world.trader.broker.buy("GOOGL", 1, 100.0)
    assert not [entry for entry in world.fake.log if entry[1] == "buy"]
