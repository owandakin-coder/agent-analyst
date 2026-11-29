"""Compares the broker's execution records with what the agent logged.

Reads the archived run logs (scripts/archive_logs.py, raw zips or compact
jsonl.gz) and reports, per order: the broker's average fill price, the price the
agent decided on, the difference, and anything that appears on one side only.

    python scripts/reconcile_fills.py results/log_archive --csv results/fills.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import zipfile
from pathlib import Path

LINE = re.compile(r'(\{"timestamp".*\})\s*$')
FILL = re.compile(r"^BROKER FILL \| (\{.*\})$")
SUBMITTED = re.compile(r"^ORDER SUBMITTED \| (BUY|SELL) (\d+) (\S+) \| id=([0-9a-f-]+)")
SIGNAL = re.compile(r"^Action \S+ -> (BUY|SELL) (\d+) (\S+) @ \$(\d+(?:\.\d+)?)")
STOP = re.compile(r"^TRAILING STOP triggered: (\S+) dropped .* now \$(\d+(?:\.\d+)?)")


def messages(root: Path):
    """(timestamp, message) of every trading log line under root, de-duplicated."""
    seen = set()
    for path in sorted(root.rglob("*")):
        if path.suffix == ".zip":
            try:
                with zipfile.ZipFile(path) as bundle:
                    texts = [bundle.read(n).decode("utf-8", "replace") for n in bundle.namelist()]
            except zipfile.BadZipFile:
                continue
        elif path.name.endswith(".jsonl.gz"):
            texts = [gzip.decompress(path.read_bytes()).decode("utf-8")]
        else:
            continue
        for text in texts:
            for line in text.splitlines():
                if '"logger"' not in line:
                    continue
                found = LINE.search(line)
                if not found:
                    continue
                try:
                    record = json.loads(found.group(1))
                except ValueError:
                    continue
                key = (record.get("timestamp"), record.get("message"))
                if key not in seen:
                    seen.add(key)
                    yield key


def reconcile(events) -> list[dict]:
    fills: dict[str, dict] = {}
    submitted: dict[str, dict] = {}
    decisions: list[tuple[str, str, str, float]] = []  # time, side, ticker, price
    for stamp, text in sorted(events, key=lambda e: e[0] or ""):
        if match := FILL.match(text or ""):
            fills[json.loads(match.group(1))["id"]] = json.loads(match.group(1))
        elif match := SIGNAL.match(text or ""):
            decisions.append((stamp, match.group(1), match.group(3), float(match.group(4))))
        elif match := STOP.match(text or ""):
            decisions.append((stamp, "SELL", match.group(1), float(match.group(2))))
        elif match := SUBMITTED.match(text or ""):
            side, qty, ticker, order_id = match.groups()
            price = next((p for t, s, k, p in reversed(decisions)
                          if s == side and k == ticker and t[:10] == stamp[:10] and t <= stamp), None)
            submitted[order_id] = {"time": stamp, "side": side, "ticker": ticker,
                                   "qty": float(qty), "decision_price": price}
    by_order: dict[str, list[dict]] = {}
    for fill in fills.values():
        by_order.setdefault(str(fill["order_id"]), []).append(fill)
    rows = []
    for order_id in sorted(set(by_order) | set(submitted)):
        parts, order = by_order.get(order_id, []), submitted.get(order_id)
        qty = sum(float(p["qty"]) for p in parts)
        average = sum(float(p["qty"]) * float(p["price"]) for p in parts) / qty if qty else None
        side = order["side"] if order else str(parts[0]["side"]).upper().replace("SELL_SHORT", "SELL")
        decision = order["decision_price"] if order else None
        slippage = None
        if average and decision:
            slippage = round((1 if side == "BUY" else -1) * (average / decision - 1) * 10_000, 1)
        if not parts:
            status = "logged_but_no_broker_fill"
        elif not order:
            status = "broker_fill_not_logged"
        elif qty != order["qty"]:
            status = "quantity_differs"
        else:
            status = "matched"
        rows.append({
            "order_id": order_id, "time": order["time"] if order else parts[0]["transaction_time"],
            "side": side, "ticker": order["ticker"] if order else parts[0]["symbol"],
            "logged_qty": order["qty"] if order else None, "filled_qty": qty or None,
            "decision_price": decision, "fill_price": round(average, 4) if average else None,
            "slippage_bps": slippage, "status": status,
        })
    return sorted(rows, key=lambda r: r["time"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = reconcile(messages(args.archive))
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    slips = [r["slippage_bps"] for r in rows if r["slippage_bps"] is not None]
    print(f"orders: {len(rows)} {counts}")
    if slips:
        print(f"slippage vs decision price (bps, positive = worse): mean {sum(slips) / len(slips):.1f}, "
              f"worst {max(slips):.1f}, n={len(slips)}")
    elif not counts.get("matched"):
        print("No broker fill records yet: the worker writes them on its next market-hours cycle.")
    if args.csv and rows:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
