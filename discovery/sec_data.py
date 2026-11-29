"""Free official fundamentals and filings from data.sec.gov.

* XBRL "frames": one concept for every filer for one period (one request each).
* "submissions": per company ticker, exchange, industry code and recent filings.

SEC asks clients to stay under 10 requests a second. Set SEC_USER_AGENT to
identify yourself; the default names the tool only.
"""
from __future__ import annotations

import gzip
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

BASE = "https://data.sec.gov"
USER_AGENT = os.getenv("SEC_USER_AGENT", "ATZMA research client (generic)")
MIN_INTERVAL = 0.15
_lock = threading.Lock()
_last_request = [0.0]

# name -> (taxonomy tags tried in order, unit, instant?)
CONCEPTS = {
    "revenue": (("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                 "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"), "USD", False),
    "operating_income": (("OperatingIncomeLoss",), "USD", False),
    "net_income": (("NetIncomeLoss",), "USD", False),
    "operating_cash_flow": (("NetCashProvidedByUsedInOperatingActivities",), "USD", False),
    "assets": (("Assets",), "USD", True),
    "current_assets": (("AssetsCurrent",), "USD", True),
    "liabilities": (("Liabilities",), "USD", True),
    "current_liabilities": (("LiabilitiesCurrent",), "USD", True),
    "equity": (("StockholdersEquity",
                "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"), "USD", True),
    "cash": (("CashAndCashEquivalentsAtCarryingValue",
              "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"), "USD", True),
    "retained_earnings": (("RetainedEarningsAccumulatedDeficit",), "USD", True),
    "long_term_debt": (("LongTermDebtNoncurrent", "LongTermDebt"), "USD", True),
}
SHARES_TAGS = (("dei", "EntityCommonStockSharesOutstanding", True),
               ("us-gaap", "CommonStockSharesOutstanding", True),
               ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding", False))


def fetch_json(url: str, cache: Path | None = None, max_age_days: float = 7.0) -> dict | None:
    """Cached, rate-limited GET. None for a concept/company the SEC does not have."""
    if cache and cache.exists() and (time.time() - cache.stat().st_mtime) < max_age_days * 86400:
        return json.loads(gzip.decompress(cache.read_bytes()))
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(4):
        with _lock:
            wait = MIN_INTERVAL - (time.monotonic() - _last_request[0])
            if wait > 0:
                time.sleep(wait)
            _last_request[0] = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(gzip.compress(body))
            return json.loads(body)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 403:
                raise RuntimeError("SEC refused the request; set SEC_USER_AGENT to identify yourself") from exc
            time.sleep(2 ** attempt)
        except OSError:
            time.sleep(2 ** attempt)
    raise RuntimeError(f"SEC request failed: {url}")


def frame(tag: str, unit: str, period: str, cache_dir: Path, taxonomy: str = "us-gaap") -> pd.DataFrame:
    url = f"{BASE}/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"
    payload = fetch_json(url, cache_dir / "frames" / f"{taxonomy}_{tag}_{period}.json.gz")
    if not payload:
        return pd.DataFrame(columns=["cik", "val", "end", "entityName"])
    return pd.DataFrame(payload["data"])


def calendar_periods(today: date, instant: bool, count: int = 5) -> list[str]:
    """The last `count` calendar quarters that can have been filed, newest first."""
    year, quarter = today.year, (today.month - 1) // 3 + 1
    periods = []
    for _ in range(count):
        quarter -= 1
        if quarter == 0:
            year, quarter = year - 1, 4
        periods.append(f"CY{year}Q{quarter}{'I' if instant else ''}")
    return periods


def _first_value(tags, unit: str, periods: list[str], cache_dir: Path, taxonomy: str = "us-gaap") -> pd.Series:
    """Per company the value from the newest period (then the first tag) that has one."""
    merged = pd.Series(dtype=float)
    for period in periods:
        for tag in tags:
            data = frame(tag, unit, period, cache_dir, taxonomy)
            if data.empty:
                continue
            values = data.drop_duplicates("cik").set_index("cik")["val"].astype(float)
            merged = merged.combine_first(values) if len(merged) else values
    return merged


def fundamentals(today: date, cache_dir: Path) -> pd.DataFrame:
    """One row per CIK: latest balance sheet, last two fiscal years, shares a year apart."""
    year = today.year - 1 if today.month >= 5 else today.year - 2
    columns: dict[str, pd.Series] = {}
    for name, (tags, unit, instant) in CONCEPTS.items():
        if instant:
            columns[name] = _first_value(tags, unit, calendar_periods(today, True, 4), cache_dir)
        else:
            columns[name] = _first_value(tags, unit, [f"CY{year}"], cache_dir)
            columns[f"{name}_prior"] = _first_value(tags, unit, [f"CY{year - 1}"], cache_dir)
    # Latest quarter against the same quarter a year earlier.
    quarters = calendar_periods(today, False, 3)
    latest, ago = pd.Series(dtype=float), pd.Series(dtype=float)
    for period in quarters[1:] + quarters[:1]:
        before = f"CY{int(period[2:6]) - 1}{period[6:]}"
        now_values = _first_value(CONCEPTS["revenue"][0], "USD", [period], cache_dir)
        then_values = _first_value(CONCEPTS["revenue"][0], "USD", [before], cache_dir)
        both = now_values.index.intersection(then_values.index)
        latest = now_values.loc[both].combine_first(latest)
        ago = then_values.loc[both].combine_first(ago)
    columns["quarter_revenue"], columns["quarter_revenue_year_ago"] = latest, ago
    instant_periods = calendar_periods(today, True, 4)
    year_ago = [f"CY{int(p[2:6]) - 1}{p[6:]}" for p in instant_periods]
    for label, periods in (("shares", instant_periods), ("shares_year_ago", year_ago)):
        values = pd.Series(dtype=float)
        for taxonomy, tag, instant in SHARES_TAGS:
            wanted = periods if instant else [p.rstrip("I") for p in periods]
            found = _first_value((tag,), "shares", wanted, cache_dir, taxonomy)
            values = values.combine_first(found) if len(values) else found
        columns[label] = values
    table = pd.DataFrame(columns)
    table.index.name = "cik"
    return table


def company_profile(cik: int, cache_dir: Path) -> dict | None:
    """Ticker, exchange, industry and the filing flags of the last year."""
    payload = fetch_json(f"{BASE}/submissions/CIK{int(cik):010d}.json",
                         cache_dir / "submissions" / f"{int(cik)}.json.gz")
    if not payload:
        return None
    recent = payload.get("filings", {}).get("recent", {})
    return {
        "cik": int(cik), "name": payload.get("name"),
        "tickers": payload.get("tickers") or [], "exchanges": payload.get("exchanges") or [],
        "sic": int(payload.get("sic") or 0), "industry": payload.get("sicDescription") or "",
        **filing_flags(recent, date.today()),
    }


def filing_flags(recent: dict, today: date) -> dict:
    """Material events from the last year's forms and 8-K item numbers."""
    flags = {"bankruptcy_8k": 0, "delisting_notice_8k": 0, "restatement_8k": 0, "material_contracts_90d": 0,
             "unregistered_share_sales": 0, "offering_filings": 0, "late_filings": 0, "last_8k": None}
    rows = zip(recent.get("form", []), recent.get("filingDate", []),
               recent.get("items", []) or [""] * len(recent.get("form", [])))
    for form, filed, items in rows:
        try:
            age = (today - date.fromisoformat(filed)).days
        except (TypeError, ValueError):
            continue
        if age > 365:
            continue
        codes = set(str(items or "").split(","))
        if form.startswith("8-K"):
            flags["last_8k"] = max(flags["last_8k"] or filed, filed)
            flags["bankruptcy_8k"] += "1.03" in codes
            flags["delisting_notice_8k"] += "3.01" in codes
            flags["restatement_8k"] += "4.02" in codes
            flags["unregistered_share_sales"] += "3.02" in codes
            flags["material_contracts_90d"] += "1.01" in codes and age <= 90
        elif form in {"S-1", "S-3", "F-1", "F-3", "424B5", "424B4"}:
            flags["offering_filings"] += 1
        elif form.startswith("NT 10-"):
            flags["late_filings"] += 1
    return flags


def profiles(ciks, cache_dir: Path, workers: int = 6) -> pd.DataFrame:
    with ThreadPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(lambda c: company_profile(c, cache_dir), ciks) if r]
    return pd.DataFrame(rows)
