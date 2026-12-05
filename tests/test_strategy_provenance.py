from live_trader import LiveTrader


def test_effective_core_override_changes_measurement_identity(monkeypatch):
    trader = object.__new__(LiveTrader)
    trader.tickers = ["SPY", "AAPL"]
    monkeypatch.setenv("ATZMA_CORE_WEIGHT", "0.50")
    original = trader._strategy_config_hash()
    assert trader._strategy_config_hash() == original
    monkeypatch.setenv("ATZMA_CORE_WEIGHT", "0.25")
    assert trader._strategy_config_hash() != original


def test_entry_pause_and_signal_source_have_distinct_identity(monkeypatch):
    trader = object.__new__(LiveTrader)
    trader.tickers = ["SPY"]
    monkeypatch.setenv("ATZMA_ENTRIES_PAUSED", "false")
    original = trader._strategy_config_hash()
    monkeypatch.setenv("ATZMA_ENTRIES_PAUSED", "true")
    paused = trader._strategy_config_hash()
    assert paused != original
    monkeypatch.setattr("live_trader.SIGNAL_SOURCE", "different-test-source")
    assert trader._strategy_config_hash() != paused
