import json
from pathlib import Path

import pytest

from discovery import source_triage, source_watch


@pytest.mark.parametrize("stage", ["serialize", "write", "flush", "fsync", "replace"])
def test_snapshot_failure_preserves_prior_bytes_and_cleans_temp(tmp_path, monkeypatch, stage):
    path = tmp_path / "source_watch.json"
    path.write_bytes(b'{"previous": "exact bytes"}')
    before = path.read_bytes()
    real_temp = source_watch.tempfile.NamedTemporaryFile

    class InterruptedFile:
        def __init__(self, *args, **kwargs):
            self.handle = real_temp(*args, **kwargs)
            self.name = self.handle.name
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.handle.close()
        def write(self, text):
            if stage == "write":
                self.handle.write(text[:5])
                raise OSError("partial temp write")
            return self.handle.write(text)
        def flush(self):
            if stage == "flush":
                raise OSError("flush interrupted")
            self.handle.flush()
        def fileno(self):
            return self.handle.fileno()

    def fail(*args):
        raise OSError("injected persistence failure")
    monkeypatch.setattr(source_watch.tempfile, "NamedTemporaryFile", InterruptedFile)
    if stage == "fsync":
        monkeypatch.setattr(source_watch.os, "fsync", fail)
    if stage == "replace":
        monkeypatch.setattr(source_watch.os, "replace", fail)
    with pytest.raises((OSError, ValueError)):
        source_watch._save_snapshot(path, {"current": float("nan") if stage == "serialize" else "new"})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("existing", [True, False])
def test_watch_failure_after_triage_recovers_without_duplicate_ids_or_lost_reviews(tmp_path, monkeypatch, existing):
    path = tmp_path / "source_watch.json"
    before = None
    if existing:
        report = source_watch.watch(tmp_path, lambda url: b"old")
        source_triage.decide(tmp_path, report["triage"]["pending"][0]["id"], "rejected", "No useful change")
        before = path.read_bytes()
    real_replace = source_watch.os.replace
    def fail_watch_only(src, dest):
        if Path(dest).name == "source_watch.json":
            raise OSError("watch replacement interrupted after triage success")
        return real_replace(src, dest)
    monkeypatch.setattr(source_watch.os, "replace", fail_watch_only)
    with pytest.raises(OSError):
        source_watch.watch(tmp_path, lambda url: b"new")
    assert path.read_bytes() == before if existing else not path.exists()
    queue_before = (tmp_path / "source_triage.json").read_bytes()
    if existing:
        assert b'"rejected"' in queue_before and b'No useful change' in queue_before
    assert sorted(p.name for p in tmp_path.iterdir()) == (["source_triage.json", "source_watch.json"] if existing else ["source_triage.json"])
    monkeypatch.setattr(source_watch.os, "replace", real_replace)
    report = source_watch.watch(tmp_path, lambda url: b"new")
    assert report["triage"]["added"] == 0
    assert (tmp_path / "source_triage.json").read_bytes() == queue_before
    snapshot = json.loads(path.read_text())
    assert set(snapshot) == set(source_watch.SOURCES)
    assert all(row["sha256"] == source_watch.hashlib.sha256(b"new").hexdigest() for row in snapshot.values())
    assert source_watch.watch(tmp_path, lambda url: b"new")["changed_sources"] == []


@pytest.mark.parametrize("broken", [b'{"partial":', b'[]', b'{"sec_data_api": "bad row"}'])
def test_corrupt_snapshot_is_not_reset_and_neither_fetch_nor_queue_is_touched(tmp_path, broken):
    path = tmp_path / "source_watch.json"
    path.write_bytes(broken)
    queue = tmp_path / "source_triage.json"
    queue.write_bytes(b"preserve even this unparsed queue")
    def forbidden(url):
        raise AssertionError("Corrupt watch must fail before fetching")
    with pytest.raises(ValueError):
        source_watch.watch(tmp_path, forbidden)
    assert path.read_bytes() == broken
    assert queue.read_bytes() == b"preserve even this unparsed queue"
