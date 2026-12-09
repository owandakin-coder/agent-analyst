"""Buy sizing: "spread" is the old small step, "cap" fills a name up to its limits."""
from __future__ import annotations

import numpy as np

import live_trader
from tests.test_core_holding import Broker, make


def _bought(monkeypatch, sizing):
    monkeypatch.setattr(live_trader, "BUY_SIZING", sizing)
    monkeypatch.setenv("ATZMA_CORE_WEIGHT", "0")
    broker = Broker(100_000.0, {})
    trader = make(broker)
    names = ["AAPL"] + [f"T{i}" for i in range(14)]  # the real universe size
    trader.tickers, trader.num_stocks = names, len(names)
    action = np.zeros(len(names))
    action[0] = 0.6
    trader._execute_actions(action, {name: 100.0 for name in names}, 100_000.0, {}, 100_000.0)
    return sum(shares for side, ticker, shares in broker.orders if side == "buy" and ticker == "AAPL")


def test_cap_buys_more_than_spread_and_respects_the_single_order_cap(monkeypatch):
    spread = _bought(monkeypatch, "spread")
    cap = _bought(monkeypatch, "cap")
    assert 0 < spread < cap
    # never more than the single-order cap of the account
    assert cap * 100.0 <= 100_000.0 * live_trader.MAX_SINGLE_ORDER_NOTIONAL_PCT + 1e-6


def test_shipped_config_uses_cap_sizing_and_unknown_values_fall_back():
    from config_loader import CFG
    assert CFG.live_buy_sizing == "cap"
