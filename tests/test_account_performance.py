import pytest

from account_performance import summarize_marks


def mark(day, equity, account="a", spy=100, user="u"):
    return dict(user_id=user, broker_account_id=account,
                observed_at=f"2026-12-{day:02d}T16:00:00+00:00", equity=equity,
                benchmark_price=spy, cash=10)


def test_orders_marks_and_measures_losses_and_recovery():
    report = summarize_marks([mark(3, 99, spy=102), mark(1, 100), mark(2, 90)])
    window = report["accounts"][0]["all_observations"]
    assert window["equity_change"] == -1
    assert window["equity_change_pct"] == pytest.approx(-1)
    assert window["observed_max_drawdown_pct"] == pytest.approx(10)
    assert window["spy_price_change_pct"] == pytest.approx(2)
    assert report["accounts"][0]["strategy_profit_verified"] is False


def test_never_pools_accounts_or_users():
    rows = [mark(1, 100), mark(2, 110), mark(1, 500, account="b"),
            mark(2, 400, account="b"), mark(1, 900, user="other")]
    results = summarize_marks(rows)["accounts"]
    assert len(results) == 3
    assert [r["all_observations"]["equity_change"] for r in results] == [10, -100, 0]
    assert "user_id" not in str(results) and "broker_account_id" not in str(results)


def test_missing_endpoint_benchmark_is_not_substituted():
    result = summarize_marks([mark(1, 100, spy=None), mark(2, 110)])["accounts"][0]
    assert result["all_observations"]["spy_price_change_pct"] is None


@pytest.mark.parametrize("equity", [0, -1, float("nan"), float("inf")])
def test_invalid_equity_is_rejected(equity):
    with pytest.raises(ValueError):
        summarize_marks([mark(1, equity)])


def test_missing_scope_and_duplicate_timestamp_are_rejected():
    with pytest.raises(ValueError):
        summarize_marks([mark(1, 100, account=None)])
    with pytest.raises(ValueError):
        summarize_marks([mark(1, 100), mark(1, 110)])


def test_short_window_is_not_annualized_or_claimed_as_profit():
    result = summarize_marks([mark(1, 100), mark(10, 90)])["accounts"][0]
    assert result["last_7_calendar_days"]["marks"] == 1
    assert result["last_7_calendar_days"]["equity_change"] == 0
    assert result["cashflow_adjusted"] is False


def test_empty_history_remains_explicit():
    assert summarize_marks([])["accounts"] == []


def test_configuration_changes_never_pool_disjoint_epochs():
    rows = [dict(mark(day, value), strategy_config_hash=config, model_id="m", signal_source="trend")
            for day, value, config in [(1, 100, "A"), (2, 110, "A"), (3, 80, "B"), (4, 90, "A")]]
    epochs = summarize_marks(rows)["accounts"][0]["configuration_epochs"]
    assert [e["strategy_config_hash"] for e in epochs] == ["A", "B", "A"]
    assert [e["observations"]["equity_change"] for e in epochs] == [10, 0, 0]


def test_legacy_marks_are_not_given_verified_configuration():
    epochs = summarize_marks([mark(1, 100)])["accounts"][0]["configuration_epochs"]
    assert epochs[0]["configuration_verified"] is False


def test_model_change_starts_new_epoch_even_with_same_config():
    rows = [dict(mark(day, value), strategy_config_hash="A", model_id=model)
            for day, value, model in [(1, 100, "m1"), (2, 105, "m2")]]
    assert len(summarize_marks(rows)["accounts"][0]["configuration_epochs"]) == 2
