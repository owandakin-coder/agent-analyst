"""Durable local improvement claims. Expiry requires reconciliation, never blind takeover."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import tempfile


def time_value(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("Aware UTC time required")
    return result.astimezone(timezone.utc)


@contextmanager
def guard(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a+b") as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0"); lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def load(path):
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("schema") != 1:
            raise ValueError("Unknown autonomy state schema")
        return state
    return {"schema":1, "active":None, "last_attempt":None, "last_success":None,
            "next_due":None, "history":[]}


def save(path, state):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            json.dump(state, f, indent=2, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def operate(path: Path, action: str, *, owner=None, task=None, evidence_key="unspecified", evidence=None,
            phase=None, outcome=None, now=None):
    now = time_value(now) if now else datetime.now(timezone.utc)
    with guard(path):
        state = load(path)
        active = state["active"]
        if action == "status":
            status = ("busy" if now < time_value(active["lease_until"]) else "reconcile_required") if active else (
                "due" if not state["next_due"] or now >= time_value(state["next_due"]) else "not_due")
            return {"status":status, **{k:v for k,v in state.items() if k!="history"},
                    "history_count":len(state["history"]),"recent_history":state["history"][-3:]}
        if not owner or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}",owner):
            raise ValueError("Explicit valid owner required")
        if action == "claim":
            if active:
                return {"status":"busy" if now < time_value(active["lease_until"]) else "reconcile_required", "active":active}
            if state["next_due"] and now < time_value(state["next_due"]):
                return {"status":"not_due", "next_due":state["next_due"]}
            if not task or not re.fullmatch(r"[a-z0-9_-]{1,100}",task):
                raise ValueError("Stable task slug required")
            if any(h["owner"]==owner for h in state["history"]):
                raise ValueError("Claim owner must be unique for every run")
            if any(h["task"]==task and h["evidence_key"]==evidence_key and h["outcome"] in {"completed","rejected","blocked"} for h in state["history"]):
                return {"status":"no_new_evidence"}
            state["active"] = {"owner":owner,"task":task,"evidence_key":evidence_key,"phase":"working",
                               "started_at":now.isoformat(),"lease_until":(now+timedelta(hours=1)).isoformat()}
            state["last_attempt"] = now.isoformat()
        elif action == "reconcile":
            if not active or now < time_value(active["lease_until"]):
                raise ValueError("Only an expired claim can be reconciled")
            if not evidence or not all(evidence.get(k) is True for k in
                    ("no_active_writer","remote_state_checked","prior_work_reconciled")) or not evidence.get("details"):
                raise ValueError("Reconciliation evidence required; expiry does not authorize takeover")
            state["history"].append({**active,"outcome":"reconciled","finished_at":now.isoformat(),
                                     "reconciled_by":owner,"evidence":evidence})
            state["active"] = None
            state["next_due"] = now.isoformat()
        else:
            if not active or active["owner"] != owner or now >= time_value(active["lease_until"]):
                raise ValueError("Active unexpired owned claim required")
            if action == "renew":
                active["lease_until"] = (now+timedelta(hours=1)).isoformat()
            elif action == "phase":
                if phase not in {"working","review","validating","awaiting_ci","awaiting_deploy"}:
                    raise ValueError("Invalid phase")
                active["phase"] = phase
                if evidence is not None:
                    if not isinstance(evidence,dict):
                        raise ValueError("Checkpoint evidence must be a JSON object")
                    active["checkpoint"] = evidence
            elif action == "finish":
                if outcome not in {"completed","rejected","blocked"} or not isinstance(evidence,dict) or not evidence.get("summary"):
                    raise ValueError("Terminal outcome and evidence summary required")
                if outcome == "completed":
                    roles = {r.get("role") for r in evidence.get("reviews",[]) if r.get("decision")=="approve"}
                    commit=evidence.get("commit","");diff=evidence.get("diff_sha256","")
                    approvals=[r for r in evidence.get("reviews",[]) if r.get("decision")=="approve" and r.get("role") in {"research","critic"}]
                    identities={r.get("agent_id") for r in approvals if r.get("agent_id")}
                    if (not {"research","critic"} <= roles or len(identities)<2
                            or not re.fullmatch(r"[0-9a-f]{40}",commit) or not re.fullmatch(r"[0-9a-f]{64}",diff)
                            or any(r.get("reviewed_diff_sha256")!=diff or not r.get("agent_id") for r in approvals)
                            or evidence.get("tests_passed") is not True or evidence.get("ci")!="success"
                            or evidence.get("ci_commit")!=commit or not isinstance(evidence.get("ci_run"),int)
                            or evidence["ci_run"]<=0 or evidence.get("published") is not True
                            or evidence.get("head_lease_verified") is not True):
                        raise ValueError("Completion requires independent approvals, tests, commit and successful CI")
                    state["last_success"] = now.isoformat()
                state["history"].append({**active,"outcome":outcome,"finished_at":now.isoformat(),"evidence":evidence})
                state["active"] = None
                state["next_due"] = (now+timedelta(hours=4)).isoformat()
            else:
                raise ValueError("Unknown autonomy action")
        save(path, state)
        return {"status":"saved", **state}
