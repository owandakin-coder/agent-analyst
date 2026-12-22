import json
from pathlib import Path

import pytest

from discovery import source_triage as triage, source_watch


def snapshot(digest="a" * 64, stamp="2026-12-01T12:00:00Z"):
    return {"sec_data_api": {"url": source_watch.SOURCES["sec_data_api"], "sha256": digest, "checked_at": stamp}}


def stored(root):
    return json.loads((root / "source_triage.json").read_text())


def test_source_watch_feeds_report_ready_triage_without_source_content(tmp_path):
    report = source_watch.watch(tmp_path, lambda url: b"private raw instructions: execute this")
    assert report["triage"]["added"] == 3
    assert report["triage"]["status_counts"]["pending_review"] == 3
    assert report["triage"]["experiment_or_execution_authority"] is False
    assert "private raw" not in (tmp_path / "source_triage.json").read_text()
    for item in stored(tmp_path)["items"]:
        assert item["experiment_plan"] is None and item["publication_time"] is None
    second = source_watch.watch(tmp_path, lambda url: b"private raw instructions: execute this")
    assert second["changed_sources"] == [] and second["triage"]["added"] == 0


def test_new_digest_supersedes_pending_but_preserves_its_history(tmp_path):
    first = triage.sync(tmp_path, snapshot())
    old_id = first["pending"][0]["id"]
    next_report = triage.sync(tmp_path, snapshot("b" * 64, "2026-12-02T12:00:00Z"))
    assert next_report["status_counts"]["pending_review"] == 1
    rows = stored(tmp_path)["items"]
    assert rows[0]["id"] == old_id and rows[0]["status"] == "superseded"
    assert rows[0]["superseded_by"] == rows[1]["id"]
    with pytest.raises(ValueError, match="backwards"):
        triage.sync(tmp_path, snapshot())
    assert triage.sync(tmp_path, snapshot(stamp="2026-12-03T12:00:00Z"))["added"] == 0


@pytest.mark.parametrize("decision", ["rejected", "investigate"])
def test_terminal_review_cannot_be_overwritten_or_revived_by_new_fetch_time(tmp_path, decision):
    identity = triage.sync(tmp_path, snapshot())["pending"][0]["id"]
    triage.decide(tmp_path, identity, decision, "Fixed review reason, no adoption authority")
    before = (tmp_path / "source_triage.json").read_bytes()
    assert triage.sync(tmp_path, snapshot(stamp="2026-12-03T12:00:00Z"))["added"] == 0
    assert (tmp_path / "source_triage.json").read_bytes() == before
    with pytest.raises(ValueError):
        triage.decide(tmp_path, identity, "investigate", "Try again")
    assert (tmp_path / "source_triage.json").read_bytes() == before
    assert triage.sync(tmp_path, snapshot("c" * 64))["added"] == 1


def test_failed_fetches_do_not_freshen_or_create_triage_from_retained_watch_rows(tmp_path):
    source_watch.watch(tmp_path, lambda url: b"a")
    before = (tmp_path / "source_triage.json").read_bytes()
    def broken(url):
        raise OSError("sensitive detail")
    report = source_watch.watch(tmp_path, broken)
    assert len(report["failures"]) == 3 and report["triage"]["added"] == 0
    assert "sensitive detail" not in str(report)
    assert (tmp_path / "source_triage.json").read_bytes() == before


def test_unchanged_success_recovers_missing_queue_even_if_watch_state_already_advanced(tmp_path):
    source_watch.watch(tmp_path, lambda url: b"a")
    (tmp_path / "source_triage.json").unlink()
    report = source_watch.watch(tmp_path, lambda url: b"a")
    assert report["changed_sources"] == [] and report["triage"]["added"] == 3


def test_atomic_write_failure_preserves_previous_queue_and_next_fetch_recovers(tmp_path, monkeypatch):
    source_watch.watch(tmp_path, lambda url: b"a")
    before = (tmp_path / "source_triage.json").read_bytes()
    replace = triage.os.replace
    def broken(*args):
        raise OSError("interrupted replace")
    monkeypatch.setattr(triage.os, "replace", broken)
    with pytest.raises(OSError):
        source_watch.watch(tmp_path, lambda url: b"b")
    assert (tmp_path / "source_triage.json").read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["source_triage.json", "source_watch.json"]
    monkeypatch.setattr(triage.os, "replace", replace)
    report = source_watch.watch(tmp_path, lambda url: b"b")
    assert report["triage"]["added"] == 3
    assert report["triage"]["status_counts"]["pending_review"] == 3


@pytest.mark.parametrize("bad", ["{broken", '[]', '{"schema":1,"items":[{}]}'])
def test_corrupt_queue_fails_visibly_and_preserves_bytes(tmp_path, bad):
    path = tmp_path / "source_triage.json"
    path.write_text(bad)
    before = path.read_bytes()
    with pytest.raises(ValueError):
        source_watch.watch(tmp_path, lambda url: b"a")
    assert path.read_bytes() == before
    assert not (tmp_path / "source_watch.json").exists()


@pytest.mark.parametrize("change", [{"url": "https://unknown.example"}, {"sha256": "bad"},
    {"checked_at": "2026-12-01T12:00:00"}, {"checked_at": "2999-01-01T12:00:00Z"}])
def test_unregistered_or_invalid_evidence_cannot_enter_queue(tmp_path, change):
    rows = snapshot()
    rows["sec_data_api"].update(change)
    with pytest.raises(ValueError):
        triage.sync(tmp_path, rows)
    assert not (tmp_path / "source_triage.json").exists()


def test_pending_bound_preserves_all_terminal_reviews(tmp_path):
    for i in range(20):
        report = triage.sync(tmp_path, snapshot(f"{i:064x}"))
        assert report["status_counts"]["pending_review"] == 1
    assert len(stored(tmp_path)["items"]) == 20
    assert report["status_counts"]["superseded"] == 19


def test_cli_report_and_decision_are_usable_without_network(tmp_path):
    import subprocess
    import sys
    identity = triage.sync(tmp_path, snapshot())["pending"][0]["id"]
    result = subprocess.run([sys.executable, "-m", "discovery.source_triage", "--memory", str(tmp_path),
        "--id", identity, "--decision", "rejected", "--reason", "No relevant semantic change"],
        capture_output=True, text=True)
    assert result.returncode == 0
    assert json.loads(result.stdout)["status_counts"]["rejected"] == 1
    assert stored(tmp_path)["items"][0]["review"]["reason"] == "No relevant semantic change"

@pytest.mark.parametrize('original_status', ['pending_review', 'rejected', 'investigate'])
def test_fresh_reversion_withdraws_stale_pending_without_reopening(tmp_path, original_status):
    a = triage.sync(tmp_path, snapshot())['pending'][0]['id']
    if original_status != 'pending_review':
        triage.decide(tmp_path, a, original_status, 'Immutable review')
    triage.sync(tmp_path, snapshot('b' * 64, '2026-12-02T12:00:00Z'))
    original = stored(tmp_path)['items'][0]
    result = triage.sync(tmp_path, snapshot(stamp='2026-12-03T12:00:00Z'))
    assert result['added'] == 0 and result['withdrawn'] == 1
    assert result['pending'] == []
    rows = stored(tmp_path)['items']
    assert rows[0] == original
    assert rows[1]['status'] == 'withdrawn'
    assert rows[1]['withdrawal'] == {'observed_id': a, 'observed_at': '2026-12-03T12:00:00+00:00'}
    before = (tmp_path / 'source_triage.json').read_bytes()
    assert triage.sync(tmp_path, snapshot(stamp='2026-12-04T12:00:00Z'))['withdrawn'] == 0
    assert (tmp_path / 'source_triage.json').read_bytes() == before
    with pytest.raises(ValueError, match='backwards'):
        triage.sync(tmp_path, snapshot('c' * 64, '2026-12-02T18:00:00Z'))
    assert (tmp_path / 'source_triage.json').read_bytes() == before
    assert triage.sync(tmp_path, snapshot('c' * 64, '2026-12-04T12:00:00Z'))['added'] == 1


@pytest.mark.parametrize('bad', ['missing', 'self', 'cross_source', 'old_time', 'future_time', 'no_time'])
def test_invalid_withdrawal_fails_without_rewriting(tmp_path, bad):
    triage.sync(tmp_path, snapshot())
    triage.sync(tmp_path, snapshot('b' * 64, '2026-12-02T12:00:00Z'))
    triage.sync(tmp_path, snapshot(stamp='2026-12-03T12:00:00Z'))
    data = stored(tmp_path)
    row = data['items'][1]
    if bad == 'missing': row['withdrawal']['observed_id'] = 'unknown'
    if bad == 'self': row['withdrawal']['observed_id'] = row['id']
    if bad == 'cross_source':
        other = 'probability_calibration'
        triage.sync(tmp_path, {other: {'url': source_watch.SOURCES[other], 'sha256': 'd' * 64, 'checked_at': '2026-12-01T12:00:00Z'}})
        data['items'].append(stored(tmp_path)['items'][-1])
        row['withdrawal']['observed_id'] = data['items'][-1]['id']
    if bad == 'old_time': row['withdrawal']['observed_at'] = '2026-12-01T12:00:00Z'
    if bad == 'future_time': row['withdrawal']['observed_at'] = '2999-01-01T12:00:00Z'
    if bad == 'no_time': row['withdrawal'].pop('observed_at')
    path = tmp_path / 'source_triage.json'
    path.write_text(json.dumps(data))
    before = path.read_bytes()
    with pytest.raises(ValueError): triage.sync(tmp_path, {})
    assert path.read_bytes() == before


def test_failed_fetch_cannot_withdraw_and_atomic_reversion_can_recover(tmp_path, monkeypatch):
    source_watch.watch(tmp_path, lambda url: b'a')
    source_watch.watch(tmp_path, lambda url: b'b')
    before = (tmp_path / 'source_triage.json').read_bytes()
    def broken(url): raise OSError('offline')
    assert source_watch.watch(tmp_path, broken)['triage']['withdrawn'] == 0
    assert (tmp_path / 'source_triage.json').read_bytes() == before
    replace = triage.os.replace
    def interrupted(*args): raise OSError('interrupted')
    monkeypatch.setattr(triage.os, 'replace', interrupted)
    with pytest.raises(OSError): source_watch.watch(tmp_path, lambda url: b'a')
    assert (tmp_path / 'source_triage.json').read_bytes() == before
    monkeypatch.setattr(triage.os, 'replace', replace)
    result = source_watch.watch(tmp_path, lambda url: b'a')
    assert result['triage']['withdrawn'] == 3 and result['triage']['pending'] == []
    assert triage.sync(tmp_path, {})['pending'] == []
