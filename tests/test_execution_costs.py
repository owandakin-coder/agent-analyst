from copy import deepcopy

import pytest

from discovery.execution_costs import measure, reference, report


def order(**kw):
    r = dict(user_id="u", broker_connection_id="c", broker_account_id="a", broker_order_id="id",
             side="BUY", quantity=10, requested_price=100, filled_qty=3, filled_avg_price=101,
             submitted_at="2026-12-08T15:00:01Z", filled_at="2026-12-08T15:00:02Z",
             execution_reference=dict(bid=99, ask=101, quote_timestamp="2026-12-08T14:59:59Z",
                                      decision_price=100, captured_at="2026-12-08T15:00:00Z"))
    return {**r, **kw}


def test_sign_partial_fill_and_fresh_spread():
    b = measure(order())
    s = measure(order(side="SELL"))
    assert b["reference_notional"] == 300 and b["shortfall_usd"] == 3
    assert s["shortfall_usd"] == -3
    assert b["shortfall_bps"] == pytest.approx(100)
    assert b["spread_bps"] == pytest.approx(200)
    assert b["reference_to_fill_seconds"] == 2


def test_durable_submission_envelopes_recover_the_original_quote_reference():
    r=order()
    ref=r.pop("execution_reference")
    direct={**r,"submission_event":{"execution_reference":ref}}
    wrapped={**r,"submission_event":{"event_type":"submit_requested","payload":{"execution_reference":ref}}}
    assert measure(direct) == measure(wrapped) == measure(order())
    assert measure({**r,"submission_event":{"payload":{"payload":{"execution_reference":ref}}}})["quote_status"] == "measured"
    assert measure({**r,"submission_event":{"payload":"invalid"}})["quote_status"] == "missing_quote"


@pytest.mark.parametrize("field,value", [("filled_qty",0),("filled_qty",11),("filled_qty",float('nan')),
                                        ("filled_avg_price",None),("broker_order_id",None)])
def test_no_fill_is_invented(field,value):
    assert measure(order(**{field:value}))["status"] == "unconfirmed_fill"


def test_stale_crossed_future_and_wrong_reference_quotes_cannot_be_measured():
    for changes, status in [({"quote_timestamp":"2026-12-08T14:00:00Z"},"stale_or_future_quote"),
                            ({"quote_timestamp":"2026-12-08T15:00:10Z"},"stale_or_future_quote"),
                            ({"bid":102},"invalid_or_missing_quote"),
                            ({"decision_price":90},"reference_mismatch"),
                            ({"captured_at":"2026-12-08T15:00:10Z"},"reference_mismatch")]:
        r=order();r["execution_reference"].update(changes)
        assert measure(r)["quote_status"] == status


def test_reports_are_notional_weighted_scoped_and_do_not_sum_cumulative_receipts():
    a=order()
    b=order(broker_order_id="id2",quantity=100,filled_qty=30,filled_avg_price=99)
    r=report([a,a,b,order(broker_account_id="other"),order(user_id=None)])
    assert len(r["scopes"]) == 2 and r["excluded"] == {"duplicate":1,"unscoped":1}
    s=r["scopes"][0]
    assert s["confirmed_orders"] == 2 and s["shortfall_usd"] == -27
    assert s["notional_weighted_shortfall_bps"] == pytest.approx(-27/3300*10000)
    assert r["qualified"] is False and r["actual_fees_verified"] is False
    assert "broker_account_id" not in s
    with pytest.raises(ValueError,match="Conflicting"):
        report([a,order(filled_qty=4)])


def test_missing_reference_keeps_decision_cost_but_never_fabricates_spread():
    r=measure(order(execution_reference={}))
    assert r["shortfall_usd"] == 3 and r["spread_bps"] is None
    q=reference(100,{"source":"alpaca_latest_trade","timestamp":"2026-12-08T15:00:00Z"},captured_at="2026-12-08T15:00:01Z")
    assert q["bid"] is None and q["feed"] == "unspecified"


def test_real_broker_submission_hook_retains_reference_without_new_requests(broker, monkeypatch):
    from unittest.mock import Mock
    prepare, update = Mock(return_value={}), Mock()
    monkeypatch.setattr("broker_api.prepare_order", prepare)
    monkeypatch.setattr("broker_api.update_order", update)
    broker._last_quotes_info = {"AAPL": {"bid":99,"ask":101,"quote_timestamp":"2026-12-08T15:00:00Z"}}
    broker.buy("AAPL", shares=5, price=100)
    initial = prepare.call_args[0][0]["execution_reference"]
    submission = [x.args[0] for x in update.call_args_list if x.args[0].get("event_type")=="submit_requested"][0]
    assert initial == submission["payload"]["execution_reference"]
    assert initial["bid"] == 99 and initial["decision_price"] == 100
    broker._trading.submit_order.assert_called_once()


def test_quote_timestamp_is_not_replaced_by_fresh_trade_timestamp(broker):
    from datetime import datetime,timedelta,timezone
    from types import SimpleNamespace
    now=datetime.now(timezone.utc)
    old=now-timedelta(minutes=5)
    broker._data.get_stock_latest_quote.return_value={"AAPL":SimpleNamespace(bid_price=99,ask_price=101,timestamp=old)}
    broker._data.get_stock_latest_trade.return_value={"AAPL":SimpleNamespace(price=100,timestamp=now)}
    info=broker.get_latest_quotes_info(["AAPL"])["AAPL"]
    assert info["timestamp"] == now.isoformat()
    assert info["quote_timestamp"] == old.isoformat()
    ref=reference(100,info,captured_at=now.isoformat())
    assert measure(order(execution_reference=ref,submitted_at=(now-timedelta(seconds=1)).isoformat()))["quote_status"] == "reference_mismatch"
    # Same submission window, stale quote: a fresh trade cannot make its BBO fresh.
    r=order(execution_reference=ref,submitted_at=(now+timedelta(seconds=1)).isoformat())
    assert measure(r)["quote_status"] == "stale_or_future_quote"
