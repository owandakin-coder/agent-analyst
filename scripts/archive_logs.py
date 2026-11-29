"""Keeps a permanent copy of every GitHub Actions run log (GitHub deletes them after 90 days).

Resumable: a run already on disk is skipped. Needs GH_TOKEN (read access).

    python scripts/archive_logs.py --out results/log_archive
    python scripts/archive_logs.py --out archive --since 2026-11-01 --compact
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

REPO = os.getenv("GITHUB_REPOSITORY", "owandakin-coder/agent-analyst")
API = f"https://api.github.com/repos/{REPO}/actions"
KEEP = re.compile(r'(\{"timestamp".*?"logger": "(?:LiveTrader|BrokerAPI|RiskManager|AltData|Notifications)".*\})\s*$')
FIRST_RUN_DAY = date(2026, 5, 1)
# Requests left untouched in the hourly allowance, so other tools keep working.
RESERVE = [100]
# The latest allowance the API reported. A log download answers with a redirect:
# only that first response carries the numbers, the storage server's does not.
_QUOTA: dict = {}


def _note_quota(headers) -> None:
    remaining = headers.get("x-ratelimit-remaining") if headers is not None else None
    if remaining is not None:
        _QUOTA.update(remaining=int(remaining), reset=headers.get("x-ratelimit-reset"))


def _keep_reserve() -> None:
    if _QUOTA and _QUOTA["remaining"] < RESERVE[0]:
        reset = _QUOTA.get("reset")
        _QUOTA.clear()      # stale once the window turns over
        _sleep_until(reset)


def _get(url: str) -> bytes | None:
    """GET with the token; waits out the rate limit; None when the log is gone."""
    token = os.environ["GH_TOKEN"]
    for attempt in range(6):
        request = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "User-Agent": "ATZMA-archive"})
        try:
            with _opener.open(request, timeout=60) as response:
                _note_quota(response.headers)
                body = response.read()
            _keep_reserve()
            return body
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            if exc.code in (403, 429):
                _sleep_until(exc.headers.get("x-ratelimit-reset"))
                continue
            time.sleep(2 ** attempt)
        except OSError:
            time.sleep(2 ** attempt)
    return None


class _NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    """The log download redirects to blob storage, which must not see the token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _note_quota(headers)
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            new.remove_header("Authorization")
        return new


_opener = urllib.request.build_opener(_NoAuthRedirect())


def _sleep_until(reset: str | None) -> None:
    wait = max(30.0, float(reset or 0) - time.time() + 5)
    print(f"rate limit: waiting {wait:.0f}s", flush=True)
    time.sleep(min(wait, 3700))


def list_runs(since: date, until: date, trading_only: bool = False) -> list[dict]:
    """The API returns at most 1000 runs per query, so ask one day at a time.

    trading_only keeps the order worker's runs during US market hours, the only
    ones that write trading lines: the full history would exceed the hourly API
    allowance of a workflow token many times over.
    """
    runs, day = [], since
    while day <= until:
        page = 1
        if trading_only and day.weekday() >= 5:
            day += timedelta(days=1)
            continue
        while True:
            where = (f"{API}/workflows/execution_poll.yml/runs?created={day}T13:00:00Z..{day}T21:15:00Z"
                     if trading_only else f"{API}/runs?created={day}")
            raw = _get(f"{where}&per_page=100&page={page}&status=completed")
            batch = json.loads(raw or b"{}").get("workflow_runs", [])
            runs += [{k: r.get(k) for k in ("id", "name", "conclusion", "event", "head_sha", "created_at", "updated_at")}
                     for r in batch]
            if len(batch) < 100:
                break
            page += 1
        day += timedelta(days=1)
    return runs


def market_hours_first(runs: list[dict]) -> list[dict]:
    """Runs that can hold orders first: other workflows, then trading-hours polls."""
    def idle(run: dict) -> bool:
        if run["name"] not in ("Execution Queue Poller", "Autonomous Runtime Watchdog"):
            return False
        stamp = run["created_at"]
        weekend = date.fromisoformat(stamp[:10]).weekday() >= 5
        return run["name"] != "Execution Queue Poller" or weekend or not "13:00" <= stamp[11:16] <= "21:15"
    return sorted(runs, key=lambda r: (idle(r), r["created_at"]))


def archive(run: dict, out: Path, compact: bool) -> str:
    folder = out / re.sub(r"[^A-Za-z0-9]+", "_", run["name"] or "run").strip("_") / run["created_at"][:7]
    target = folder / f'{run["created_at"][:10]}_{run["id"]}.{"jsonl.gz" if compact else "zip"}'
    if target.exists():
        return "present"
    raw = _get(f'{API}/runs/{run["id"]}/logs')
    if raw is None:
        return "unavailable"
    if compact:
        try:
            bundle = zipfile.ZipFile(io.BytesIO(raw))
        except zipfile.BadZipFile:
            return "unavailable"
        lines = set()
        for name in bundle.namelist():
            for line in bundle.read(name).decode("utf-8", "replace").splitlines():
                found = KEEP.search(line)
                if found:
                    lines.add(found.group(1))
        if not lines:
            return "no_trading_lines"
        raw = gzip.compress("\n".join(sorted(lines)).encode("utf-8"))
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(raw)
    partial.replace(target)
    return "saved"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/log_archive")
    parser.add_argument("--since", type=date.fromisoformat, default=FIRST_RUN_DAY)
    parser.add_argument("--until", type=date.fromisoformat, default=date.today())
    parser.add_argument("--compact", action="store_true", help="keep only the trading log lines, gzipped")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reserve", type=int, default=100,
                        help="pause when fewer API requests than this remain in the hour")
    args = parser.parse_args()
    RESERVE[0] = args.reserve
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = market_hours_first(list_runs(args.since, args.until, trading_only=args.compact))
    index = out / f"runs_{args.since}_{args.until}.json"
    index.write_text(json.dumps(runs, indent=1), encoding="utf-8")
    print(f"{len(runs)} completed runs", flush=True)
    counts: dict[str, int] = {}
    with ThreadPoolExecutor(args.workers) as pool:
        for n, status in enumerate(pool.map(lambda r: archive(r, out, args.compact), runs), 1):
            counts[status] = counts.get(status, 0) + 1
            if n % 500 == 0:
                print(n, counts, flush=True)
    (out / "summary.json").write_text(json.dumps({"runs": len(runs), **counts}), encoding="utf-8")
    print("done", counts, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
