"""Complete-or-error pagination, including the existing daily logging consumer."""
from unittest.mock import Mock

import pytest

from broker_api import AlpacaBrokerAPI
from live_trader import LiveTrader


def broker_with(*pages):
    broker = AlpacaBrokerAPI.__new__(AlpacaBrokerAPI)
    broker._trading = Mock()
    broker._trading.get.side_effect = pages
    broker._call_with_retry = lambda label, fn, *args: fn(*args)
    return broker


def full(prefix="a"):
    return [{"id": f"{prefix}{i}"} for i in range(100)]


def test_empty_is_complete_but_none_is_not():
    assert broker_with([]).get_fill_activities("2026-01-01") == []
    with pytest.raises(ValueError):
        broker_with(None).get_fill_activities("2026-01-01")


def test_opaque_cursor_and_identical_overlap():
    first = full()
    broker = broker_with(first, [dict(first[-1]), {"id": "!opaque-new"}])
    assert broker.get_fill_activities("2026-01-01") == first + [{"id": "!opaque-new"}]
    params = broker._trading.get.call_args_list[1].args[1]
    assert params == {"after": "2026-01-01", "direction": "asc", "page_size": 100, "page_token": "a99"}


@pytest.mark.parametrize("page", [False, {}, "bad", [None], [{"id": ""}],
    [{"id": "  "}], [{"id": 5}], [{"id": "x", "price": float("nan")}],
    [{"id": str(i)} for i in range(101)]])
def test_malformed_pages_fail(page):
    with pytest.raises(ValueError):
        broker_with(page).get_fill_activities("2026-01-01")


def test_conflicting_duplicate_fails():
    with pytest.raises(ValueError, match="Conflicting"):
        broker_with([{"id": "a", "price": "1"}, {"id": "a", "price": "2"}]).get_fill_activities("2026-01-01")


def test_nonadvancing_page_fails():
    broker = broker_with(full(), full())
    with pytest.raises(ValueError, match="did not advance"):
        broker.get_fill_activities("2026-01-01")
    assert broker._trading.get.call_count == 2


def test_repeated_cursor_with_new_records_fails():
    broker = broker_with(full(), full("b")[:99] + [full()[-1]])
    with pytest.raises(ValueError, match="cursor repeated"):
        broker.get_fill_activities("2026-01-01")
    assert broker._trading.get.call_count == 2


def test_full_last_allowed_page_is_incomplete():
    broker = broker_with(full())
    with pytest.raises(ValueError, match="budget exhausted"):
        broker.get_fill_activities("2026-01-01", max_pages=1)
    assert broker._trading.get.call_count == 1
    assert broker_with(full(), []).get_fill_activities("2026-01-01", max_pages=2) == full()


@pytest.mark.parametrize("budget", [0, -1, 101, True, 1.5])
def test_invalid_budget_precedes_network(budget):
    broker = broker_with([])
    with pytest.raises(ValueError):
        broker.get_fill_activities("2026-01-01", max_pages=budget)
    broker._trading.get.assert_not_called()


def test_transport_failure_does_not_return_partial_history():
    with pytest.raises(OSError):
        broker_with(full(), OSError("offline")).get_fill_activities("2026-01-01")


def test_daily_consumer_retries_without_partial_logs_or_markers(caplog):
    trader = LiveTrader.__new__(LiveTrader)
    trader._alert_days = {}
    trader.broker = broker_with(full(), None, [{"id": "recovered"}])
    with caplog.at_level("INFO"):
        trader._log_broker_fills()
        assert trader._alert_days == {}
        assert not any("BROKER FILL" in record.message for record in caplog.records)
        trader._log_broker_fills()
    assert set(trader._alert_days) == {"fills_logged", "fills_backfilled"}
    assert sum("BROKER FILLS COMPLETE" in record.message for record in caplog.records) == 1
    assert sum("BROKER FILL |" in record.message for record in caplog.records) == 1
