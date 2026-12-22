"""Durable review work from hash-only source observations; no experiment authority.

Single writer: the existing ops-archive research concurrency group. Local reviewers
must serialize with it and publish archive changes with a head lease.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from discovery.source_watch import SOURCES


QUESTIONS = {
    "sec_data_api": "Does this change affect filing availability or point-in-time feature provenance?",
    "probability_calibration": "Does this change justify reviewing forecast calibration diagnostics?",
    "statistical_finance_research": "Is there a relevant falsifiable method worth a separately reviewed research plan?",
}
STATUSES = {"pending_review", "superseded", "withdrawn", "rejected", "investigate"}


def _stamp(value):
    if not isinstance(value, str):
        raise ValueError("Invalid observation timestamp")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timezone required")
    return stamp.astimezone(timezone.utc)


def _identity(source, digest):
    return hashlib.sha256(f"source-triage-v1:{source}:{digest}".encode()).hexdigest()


def _snapshot(source, row):
    if not isinstance(source, str) or source not in SOURCES or not isinstance(row, dict) or row.get("url") != SOURCES[source]:
        raise ValueError("Unregistered research source")
    digest = row.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid source fingerprint")
    observed = _stamp(row.get("checked_at"))
    if observed > datetime.now(timezone.utc):
        raise ValueError("Future source observation")
    return digest, observed.isoformat()


def _read(root):
    path = root / "source_triage.json"
    if not path.exists():
        return {"schema": 1, "items": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or type(data.get("schema")) is not int
            or data["schema"] != 1 or not isinstance(data.get("items"), list)):
        raise ValueError("Invalid source triage state")
    ids, pending = set(), set()
    for item in data["items"]:
        if not isinstance(item, dict):
            raise ValueError("Invalid source triage item")
        source = item.get("source")
        digest, observed = _snapshot(source, {"url": item.get("url"), "sha256": item.get("sha256"),
                                               "checked_at": item.get("observed_at")})
        identity = _identity(source, digest)
        if (item.get("id") != identity or identity in ids or item.get("status") not in STATUSES
                or item.get("review_question") != QUESTIONS[source] or item.get("experiment_plan") is not None):
            raise ValueError("Invalid source triage identity or status")
        ids.add(identity)
        if item["status"] == "pending_review":
            if source in pending:
                raise ValueError("Multiple pending reviews for one source")
            pending.add(source)
        elif item["status"] in {"rejected", "investigate"}:
            review = item.get("review")
            if (not isinstance(review, dict) or not isinstance(review.get("reason"), str)
                    or not 1 <= len(review["reason"].strip()) <= 2000
                    or not _stamp(observed) <= _stamp(review.get("reviewed_at")) <= datetime.now(timezone.utc)):
                raise ValueError("Missing terminal source review")
    by_id = {item["id"]: item for item in data["items"]}
    for item in data["items"]:
        if item["status"] == "withdrawn":
            withdrawal = item.get("withdrawal")
            if not isinstance(withdrawal, dict):
                raise ValueError("Missing source withdrawal observation")
            target = by_id.get(withdrawal.get("observed_id"))
            observed = _stamp(withdrawal.get("observed_at"))
            if (not target or target["source"] != item["source"] or target["id"] == item["id"]
                    or observed < max(_stamp(item["observed_at"]), _stamp(target["observed_at"]))
                    or observed > datetime.now(timezone.utc)):
                raise ValueError("Invalid source withdrawal observation")
        if item["status"] == "superseded":
            successor = by_id.get(item.get("superseded_by"))
            if (not successor or successor["source"] != item["source"] or successor["id"] == item["id"]
                    or _stamp(successor["observed_at"]) < _stamp(item["observed_at"])
                    or data["items"].index(successor) <= data["items"].index(item)):
                raise ValueError("Invalid source supersession link")
    return data


def _save(root, data):
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as handle:
            temp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, root / "source_triage.json")
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _summary(data):
    return {"items": len(data["items"]), "status_counts": {
        status: sum(i["status"] == status for i in data["items"]) for status in sorted(STATUSES)},
        "pending": [{k: item[k] for k in ("id", "source", "url", "sha256", "observed_at", "review_question")}
                    for item in data["items"] if item["status"] == "pending_review"],
        "experiment_or_execution_authority": False,
        "hash_changes_are_not_semantic_discoveries": True}


def sync(root: Path, successful_snapshots: dict):
    """Reconcile every freshly fetched snapshot, even if watch state is unchanged.

    Never pass retained rows from failed fetches. downloaded body text is not input.
    An observed time is local evidence availability, not the source publication time.
    """
    data = _read(root)
    # Validate the complete batch before mutating any in-memory item.
    snapshots = [(source, *_snapshot(source, row)) for source, row in successful_snapshots.items()]
    ids = {item["id"] for item in data["items"]}
    added, withdrawn = 0, 0
    for source, digest, observed in snapshots:
        identity = _identity(source, digest)
        source_items = [item for item in data["items"] if item["source"] == source]
        changes_pending = any(item["status"] == "pending_review" and item["id"] != identity for item in source_items)
        if identity not in ids or changes_pending:
            committed_times = [_stamp(item["observed_at"]) for item in source_items]
            committed_times.extend(_stamp(item["withdrawal"]["observed_at"])
                                   for item in source_items if item["status"] == "withdrawn")
            if committed_times and _stamp(observed) < max(committed_times):
                raise ValueError("Source observation moved backwards")
        if identity in ids:
            # A fresh reversion must not leave a different, no-longer-current
            # fingerprint actionable. Keep the known item's decision immutable.
            target = next(item for item in data["items"] if item["id"] == identity)
            for item in data["items"]:
                if item["source"] == source and item["status"] == "pending_review" and item["id"] != identity:
                    if _stamp(observed) < max(_stamp(item["observed_at"]), _stamp(target["observed_at"])):
                        raise ValueError("Source observation moved backwards")
                    item.update(status="withdrawn", withdrawal={"observed_id": identity, "observed_at": observed})
                    withdrawn += 1
            continue  # Never reopen rejected or previously superseded fingerprints.
        for item in data["items"]:
            if item["source"] == source and item["status"] == "pending_review":
                if _stamp(observed) < _stamp(item["observed_at"]):
                    raise ValueError("Source observation moved backwards")
                item.update(status="superseded", superseded_by=identity)
        data["items"].append({"id": identity, "source": source, "url": SOURCES[source],
            "sha256": digest, "observed_at": observed, "publication_time": None,
            "review_question": QUESTIONS[source], "status": "pending_review", "experiment_plan": None})
        ids.add(identity)
        added += 1
    if added or withdrawn:
        _save(root, data)
    return {**_summary(data), "added": added, "withdrawn": withdrawn}


def decide(root: Path, identity: str, decision: str, reason: str):
    """Record an immutable terminal triage outcome, never strategy approval."""
    if decision not in {"rejected", "investigate"} or not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 2000:
        raise ValueError("Expected a bounded triage reason and decision")
    data = _read(root)
    item = next((i for i in data["items"] if i["id"] == identity), None)
    if item is None or item["status"] != "pending_review":
        raise ValueError("Only a pending source review can be decided")
    item.update(status=decision, review={"reason": reason.strip(),
                                        "reviewed_at": datetime.now(timezone.utc).isoformat()})
    _save(root, data)
    return _summary(data)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--id")
    parser.add_argument("--decision", choices=["rejected", "investigate"])
    parser.add_argument("--reason")
    args = parser.parse_args()
    if any((args.id, args.decision, args.reason)):
        if not all((args.id, args.decision, args.reason)):
            parser.error("id, decision and reason are required together")
        result = decide(args.memory, args.id, args.decision, args.reason)
    else:
        result = _summary(_read(args.memory))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
