"""Bounded official-source research watch. Records changes, never executes source content."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

SOURCES = {
    "sec_data_api": "https://www.sec.gov/search-filings/edgar-application-programming-interfaces",
    "probability_calibration": "https://scikit-learn.org/stable/modules/calibration.html",
    "statistical_finance_research": "https://rss.arxiv.org/rss/q-fin.ST",
}


def watch(root: Path, fetch=None) -> dict:
    def download(url):
        request = urllib.request.Request(url, headers={"User-Agent": "ATZMA research source monitor"})
        with urllib.request.urlopen(request, timeout=10) as response:
            data = response.read(512_001)
        if len(data) > 512_000:
            raise ValueError("Source response exceeds bounded size")
        return data
    fetch = fetch or download
    path = root / "source_watch.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    current, changes, failures, successful = {}, [], [], {}
    for name, url in SOURCES.items():
        try:
            data = fetch(url)
            sha = hashlib.sha256(data).hexdigest()
            current[name] = {"url": url, "sha256": sha, "checked_at": datetime.now(timezone.utc).isoformat()}
            successful[name] = current[name]
            if previous.get(name, {}).get("sha256") != sha:
                changes.append(name)
        except Exception as exc:
            failures.append({"source": name, "error_type": type(exc).__name__})
            if name in previous:
                current[name] = previous[name]
    from discovery.source_triage import sync
    # Reconcile every success, not just changed hashes, so interrupted intake can
    # recover. Failed fetches retain prior watch rows but never freshen triage.
    triage = sync(root, successful)
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return {"changed_sources": changes, "failures": failures, "triage": triage, "source_content_is_untrusted": True,
            "automatic_code_or_strategy_changes": False}
