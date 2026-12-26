from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from cashflow_evidence import review_evidence


SCOPE = dict(user_id="private-user", broker_connection_id="private-connection", broker_account_id="private-account")
START, END, NOW = "2026-12-01T16:00:00Z", "2026-12-03T16:00:00Z", "2026-12-04T16:00:00Z"


def bundle():
    return dict(schema=1, scope=dict(SCOPE), provider="alpaca", environment="paper", currency="USD",
                endpoint="/v2/account/activities", activity_types=None,
                window_start=START, window_end=END, captured_at=NOW,
                pagination_complete=True, page_count=1, activities=[])


def activity(kind, amount="1.00", identity="event", **extra):
    return dict(id=identity, activity_type=kind, date="2026-12-02", net_amount=amount, **extra)


def review(data):
    return review_evidence(data, expected_scope=SCOPE, window_start=START, window_end=END, now=NOW)


def test_asserted_complete_export_never_verifies_profit_or_authenticates_itself():
    data = bundle()
    data.update(verified=True, cashflow_adjusted=True, strategy_profit_verified=True)
    result = review(data)
    assert result["status"] == "shape_valid_unverified"
    for key in ("cashflow_adjusted", "strategy_profit_verified", "provenance_verified", "coverage_verified"):
        assert result[key] is False
    assert result["asserted_activity_amounts_usd"] == {}
    assert review(None)["status"] == "missing"


def test_external_funding_is_separate_from_income_fees_and_fills():
    data = bundle()
    data["activities"] = [activity(k, a, str(i)) for i, (k, a) in enumerate([
        ("CSD", "100.10"), ("CSW", "-20.20"), ("DIV", "1.01"), ("INT", "-0.02"),
        ("FEE", "-0.03"), ("DIVFEE", "-0.04"), ("CSD", "0.20")])]
    data["activities"].append(dict(id="fill", activity_type="FILL", transaction_time="2026-12-02T16:00:00Z",
                                   net_amount="999999", description="manual or strategy unknown"))
    result = review(data)
    assert result["contract_valid"]
    assert result["asserted_activity_amounts_usd"] == dict(deposits="100.30", withdrawals="-20.20",
        dividends="1.01", interest="-0.02", fees="-0.07")
    assert result["activity_counts"]["fills"] == 1
    assert result["date_only_activities"] == 7
    assert "date_only_settlement_cannot_align_intraday_equity" in result["unverified_reasons"]
    assert "adjusted_return" not in result


@pytest.mark.parametrize("field", list(SCOPE))
def test_cross_scope_rejected_without_echoing_private_identifiers(field):
    data = bundle()
    data["scope"][field] = "other-private-id"
    result = review(data)
    assert "scope_mismatch" in result["issues"]
    assert "private" not in json.dumps(result)


def test_duplicates_are_idempotent_but_conflicts_block_totals():
    data = bundle()
    row = activity("CSD", "3.14")
    data["activities"] = [row, deepcopy(row)]
    result = review(data)
    assert result["unique_activities"] == 1 and result["duplicate_activities"] == 1
    assert result["asserted_activity_amounts_usd"] == {"deposits": "3.14"}
    data["activities"][1]["net_amount"] = "3.15"
    result = review(data)
    assert "conflicting_activity_identity" in result["issues"]
    assert result["asserted_activity_amounts_usd"] is None


@pytest.mark.parametrize("field", list(SCOPE))
@pytest.mark.parametrize("nested", [True, False])
def test_row_scope_cannot_be_overridden_by_envelope(field, nested):
    data = bundle()
    row = activity("CSD", "1")
    if nested:
        row["scope"] = {field: "other-private-id"}
    else:
        row[field] = "other-private-id"
    data["activities"] = [row]
    result = review(data)
    assert "activity_scope_mismatch" in result["issues"]
    assert result["asserted_activity_amounts_usd"] is None
    assert "private" not in json.dumps(result)


def test_broker_account_alias_and_malformed_row_scope_are_rejected():
    data = bundle()
    for extra in ({"account_id": "other"}, {"scope": "other"}):
        data["activities"] = [activity("DIV", **extra)]
        assert "activity_scope_mismatch" in review(data)["issues"]
    data["activities"] = [activity("DIV", account_id=SCOPE["broker_account_id"], scope=dict(SCOPE))]
    assert review(data)["contract_valid"]


@pytest.mark.parametrize("value", [None, True, 1.2, "NaN", "Infinity", "bad", "1e20", "1e-13",
                                  "1e999999", "0e999999"])
def test_invalid_decimal_amounts_fail_closed(value):
    data = bundle()
    data["activities"] = [activity("DIV", value)]
    assert "invalid_activity_amount" in review(data)["issues"]


@pytest.mark.parametrize("kind,amount", [("CSD", "-2"), ("CSW", "2"), ("CSD", "0")])
def test_transfer_sign_is_preserved_and_mismatch_rejected(kind, amount):
    data = bundle()
    data["activities"] = [activity(kind, amount)]
    assert "transfer_sign_mismatch" in review(data)["issues"]


@pytest.mark.parametrize("kind", ["TRANS", "MISC", "CORR", "JNLC", "ACATS", "NEW_CODE"])
def test_unknown_or_filter_only_types_require_review(kind):
    data = bundle()
    data["activities"] = [activity(kind)]
    result = review(data)
    assert "unreviewed_activity_type" in result["issues"]
    assert result["asserted_activity_amounts_usd"] is None


@pytest.mark.parametrize("change,reason", [
    ({"environment": "live"}, "unsupported_provider_or_environment"),
    ({"currency": "EUR"}, "unsupported_currency"),
    ({"endpoint": "/v2/account/activities/FILL"}, "filtered_or_unknown_endpoint"),
    ({"activity_types": ["FILL"]}, "filtered_or_unknown_endpoint"),
    ({"pagination_complete": False}, "pagination_not_asserted_complete"),
    ({"page_count": True}, "invalid_page_count"),
    ({"window_start": "2026-12-02T16:00:00Z"}, "window_not_covered"),
    ({"captured_at": "2026-12-05T16:00:00Z"}, "invalid_capture_time"),
    ({"captured_at": "2026-12-01T16:00:00Z"}, "invalid_capture_time"),
    ({"captured_at": "2026-12-04T16:00:00"}, "invalid_export_timestamps"),
])
def test_bad_coverage_metadata_rejected(change, reason):
    data = bundle()
    data.update(change)
    assert reason in review(data)["issues"]


@pytest.mark.parametrize("stamp,reason", [(START, "activity_outside_window"),
    ("2026-12-04T00:00:00Z", "activity_outside_window"),
    ("2026-12-02T16:00:00", "invalid_activity_time")])
def test_aware_activity_times_respect_open_start_closed_end(stamp, reason):
    data = bundle()
    data["activities"] = [dict(id="fill", activity_type="FILL", transaction_time=stamp)]
    assert reason in review(data)["issues"]
    data["activities"][0]["transaction_time"] = END
    assert review(data)["contract_valid"]


def test_cli_never_prints_input_on_error_or_diagnostic(tmp_path):
    path = tmp_path / "private.json"
    script = Path(__file__).resolve().parents[1] / "scripts/review_cashflow_evidence.py"
    path.write_text(json.dumps(dict(expected_scope=SCOPE, window_start=START, window_end=END, evidence=bundle())))
    result = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
    assert result.returncode == 0 and "private-" not in result.stdout
    path.write_text('{"secret": "private-bad-json"')
    result = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
    assert result.returncode == 2 and "private-bad-json" not in result.stdout + result.stderr

@pytest.mark.parametrize('kind', ['DIV', 'FILL'])
@pytest.mark.parametrize('currency', ['EUR', '', None, 1, False, [], {}, 'private-foreign-currency'])
def test_explicit_row_currency_cannot_be_overridden_by_usd_envelope(kind, currency):
    data = bundle()
    bad = activity(kind, '5.00', currency=currency)
    if kind == 'FILL': bad['transaction_time'] = '2026-12-02T16:00:00Z'
    data['activities'] = [activity('CSD', '100.00', 'good'), bad, deepcopy(bad)]
    result = review(data)
    assert not result['contract_valid']
    assert 'activity_currency_mismatch' in result['issues']
    assert result['asserted_activity_amounts_usd'] is None
    assert result['duplicate_activities'] == 1
    assert 'private-foreign-currency' not in json.dumps(result)
    for key in ('provenance_verified', 'coverage_verified', 'cashflow_adjusted', 'strategy_profit_verified'):
        assert result[key] is False


@pytest.mark.parametrize('kind', ['DIV', 'FILL'])
@pytest.mark.parametrize('explicit', [False, True])
def test_missing_or_explicit_usd_row_currency_remains_compatible(kind, explicit):
    data = bundle()
    row = activity(kind, '5.00')
    if explicit: row['currency'] = 'USD'
    if kind == 'FILL': row['transaction_time'] = '2026-12-02T16:00:00Z'
    data['activities'] = [row]
    assert review(data)['contract_valid']


def test_conflicting_duplicate_currency_blocks_totals():
    data = bundle()
    first = activity('DIV', '5.00', currency='USD')
    second = dict(first, currency='EUR')
    data['activities'] = [first, second]
    result = review(data)
    assert 'conflicting_activity_identity' in result['issues']
    assert result['asserted_activity_amounts_usd'] is None

BOUNDARY_TIMESTAMPS = ['0001-01-01T00:00:00+01:00', '9999-12-31T23:59:59-01:00']


@pytest.mark.parametrize('stamp', BOUNDARY_TIMESTAMPS)
@pytest.mark.parametrize('field', ['window_start', 'window_end', 'captured_at'])
def test_export_timestamp_utc_overflow_is_a_structured_issue(stamp, field):
    data = bundle()
    data[field] = stamp
    result = review(data)
    assert not result['contract_valid']
    assert 'invalid_export_timestamps' in result['issues']
    assert result['asserted_activity_amounts_usd'] is None


@pytest.mark.parametrize('stamp', BOUNDARY_TIMESTAMPS)
@pytest.mark.parametrize('kind', ['FILL', 'DIV'])
def test_row_timestamp_utc_overflow_is_a_structured_issue(stamp, kind):
    data = bundle()
    row = activity(kind)
    row['transaction_time' if kind == 'FILL' else 'date'] = stamp
    data['activities'] = [row]
    result = review(data)
    assert 'invalid_activity_time' in result['issues']
    assert result['asserted_activity_amounts_usd'] is None
    assert result['provenance_verified'] is False
    assert result['strategy_profit_verified'] is False


@pytest.mark.parametrize('stamp', BOUNDARY_TIMESTAMPS)
@pytest.mark.parametrize('field', ['window_start', 'window_end', 'now'])
def test_caller_timestamp_utc_overflow_is_value_error(stamp, field):
    args = dict(expected_scope=SCOPE, window_start=START, window_end=END, now=NOW)
    args[field] = stamp
    with pytest.raises(ValueError, match='represented in UTC'):
        review_evidence(bundle(), **args)


def test_valid_offset_timestamp_is_normalized_without_clamping():
    data = bundle()
    data['activities'] = [dict(id='fill', activity_type='FILL', transaction_time='2026-12-02T18:00:00+02:00')]
    assert review(data)['contract_valid']


@pytest.mark.parametrize('stamp', BOUNDARY_TIMESTAMPS)
@pytest.mark.parametrize('caller', [True, False])
def test_cli_boundary_timestamps_remain_private_structured_errors(tmp_path, stamp, caller):
    payload = dict(expected_scope=SCOPE, window_start=START, window_end=END, evidence=bundle())
    if caller:
        payload['window_start'] = stamp
    else:
        payload['evidence']['activities'] = [dict(id='private-sensitive-record', activity_type='FILL', transaction_time=stamp)]
    path = tmp_path / 'private.json'
    path.write_text(json.dumps(payload))
    script = Path(__file__).resolve().parents[1] / 'scripts/review_cashflow_evidence.py'
    result = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, text=True)
    assert result.returncode == (2 if caller else 1)
    report = json.loads(result.stdout)
    assert report['status'] == ('invalid_input' if caller else 'invalid')
    assert result.stderr == ''
    assert stamp not in result.stdout and 'private-sensitive-record' not in result.stdout
