"""The weekly learning cycle: scan, remember, score old predictions, report.

    python -m discovery.run_weekly --memory <dir> --logs <dir> [--scan]

Writes report_<date>.md into the memory directory and sends a short summary to
the operator. It never changes weights or trading by itself.
"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from discovery import memory, performance, stop_shadow, learning, source_watch
from discovery import market_context, forecast_diagnostics
from notifications import send_operator_alert
from scripts.reconcile_fills import messages, reconcile

# Daily returns of the live-faithful replay (2016-2026): what "behaving as tested" means.
REFERENCE_RETURNS = Path(__file__).with_name("reference_returns.csv")


def _table(frame: pd.DataFrame, last: int) -> list[str]:
    if frame.empty:
        return ["אין עדיין מספיק נתונים."]
    lines = ["| תקופה | " + " | ".join(frame.columns) + " |", "|---" * (len(frame.columns) + 1) + "|"]
    for stamp, row in frame.tail(last).iterrows():
        lines.append(f"| {stamp:%Y-%m-%d} | " + " | ".join(f"{v:+.2%}" for v in row) + " |")
    return lines


def render(when: str, daily, weekly, monthly, lessons, decay, card, proposal, reconciliation) -> str:
    lines = [f"# דוח ביצועים ולמידה {when}", "", "Paper (כסף וירטואלי) — סיכום יומנים היסטוריים, ללא אימות רווח אסטרטגיה.", "",
             "היומנים אינם מופרדים כאן לפי חשבון, חיבור או גרסת אסטרטגיה; הם עשויים לכלול פעילות ידנית והעברות כספים. "
             "שינויי ההון אינם תשואה מתואמת לתזרימים, ושלמות העמלות לא אומתה.", "",
             "תוויות השבוע והחודש הן תאריכי סוף תקופה; תקופה שטרם הסתיימה מציגה רק את הנתונים הזמינים.", "",
             "## יומי", *_table(daily, 7), "", "## שבועי", *_table(weekly, 8), "", "## חודשי", *_table(monthly, 12), "",
             "## אבחון שינויי הון מהיומנים", f"מצב אבחון: **{decay['status']}**",
             "זהו אבחון הון היסטורי בלבד. גם OK אינו אימות תקינות האסטרטגיה, רווחיות או אישור לשחרור מודל.",
             *[f"- {reason}" for reason in decay.get("reasons", [])], "",
             "## סיכום התאמות FIFO סגורות מהיומנים",
             "net_pnl הוא שם שדה היסטורי: כאן הוא סכום הפרשי מחירי כניסה ויציאה של התאמות FIFO סגורות לפי הכמויות המותאמות, לפני עמלות. "
             "הוא אינו רווח נקי מאומת, אינו כולל שיערוך החזקות פתוחות ואינו מייחס עסקאות לאסטרטגיה.", "```json",
             json.dumps(lessons, indent=1, default=str, ensure_ascii=False), "```", "",
             "## התאמת פקודות לביצועים", "```json", json.dumps(reconciliation, indent=1), "```", "",
             "## איכות התחזיות", "```json", json.dumps(card, indent=1), "```", "",
             "## הצעה לעדכון משקלים (דורשת אישור)", "```json", json.dumps(proposal, indent=1), "```"]
    return "\n".join(lines) + "\n"


def operator_summary(today, week, decay, card, shadow) -> list[str]:
    """Format the existing operator notice without fetching data or sending it."""
    summary = [f"ATZMA weekly archive report {today} (Paper)",
               "Unscoped logs may mix accounts, connections, configurations, manual activity and transfers.",
               "Equity changes are not cashflow-adjusted; fees and strategy profit remain unverified.",
               f"Archive equity diagnostic: {decay['status']} (not strategy validation or model release approval)"]
    if not week.empty:
        last = week.iloc[-1]
        summary.append("Latest archived week bucket (may be partial): " + ", ".join(f"{name} {value:+.2%}" for name, value in last.items()))
    summary.append(f"Predictions {card['predictions']}, resolved {card['resolved']}")
    ahead = shadow["forward"]
    summary.append(f"Shadow 8% stop since {stop_shadow.FORWARD_FROM}: {ahead['counted']} exits, "
                   f"{ahead['difference_usd']:+,.0f} USD versus the live stop")
    summary += decay.get("reasons", [])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--scan", action="store_true", help="run the full market scan first")
    parser.add_argument("--cache", type=Path, default=Path("cache/discovery"))
    args = parser.parse_args()

    import yfinance as yf

    from discovery.run_scan import build, download_prices

    today = date.today().isoformat()
    root = args.memory
    scans = root / "scans"
    if args.scan:
        build(scans, args.cache)
    rankings = sorted(scans.glob("ranking_*.csv"))
    latest, scan_date = pd.DataFrame(), None
    if rankings:
        latest = pd.read_csv(rankings[-1])
        stamp = rankings[-1].stem.split("_")[1]
        scan_date = stamp
        spy = yf.download("SPY", start=pd.Timestamp(stamp) - pd.Timedelta(days=10),
                          auto_adjust=True, progress=False)["Close"].squeeze()
        memory.record(root, latest, stamp, float(spy.loc[:stamp].iloc[-1]))

    predictions = memory._read(root / "predictions.jsonl")
    learned = learning.read(root)
    learning_report = {"state": "no_price_evidence", "qualified": False, "execution_authority": False}
    context = {"status": "no_price_evidence", "qualified": False, "execution_authority": False}
    missed = {}
    if predictions or learned or not latest.empty:
        tickers = sorted({p["ticker"] for p in predictions} | {p["ticker"] for p in learned if p["kind"] == "forecast"}
                         | set(latest.head(100).get("ticker", [])) | {"SPY"})
        frames = download_prices(tickers, period="2y")
        closes = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).sort_index()
        closes.index = closes.index.tz_localize(None)
        memory.resolve(root, closes)
        now = datetime.now(timezone.utc).isoformat()
        learning.resolve(root, closes, now)
        volumes = pd.DataFrame({t: f.get("Volume", pd.Series(dtype=float)) for t, f in frames.items()})
        context = market_context.build(closes, volumes, now)
        snapshots = learning.scan_snapshots(latest, closes, now, scan_date)
        for snapshot in snapshots:
            snapshot["research_context"] = {"version": market_context.VERSION,
                "asof": now, "features": context["features"].get(snapshot["ticker"], {}),
                "shortlist_breadth_above_ma200": context.get("shortlist_breadth_above_ma200"),
                "report_hash": learning.digest(context), "model_input": False}
        learning_report = learning.record(root, snapshots, now)
        learning.append(root, [{"id": "market_context:" + learning.digest(context),
                               "kind": "market_context", "issued_at": now, "report": context}])
    universes = sorted(scans.glob("universe_*.csv"))
    older = [u for u in universes if (date.today() - date.fromisoformat(u.stem.split("_")[1])).days >= 28]
    if older:
        universe = pd.read_csv(older[-1])
        frames = download_prices(sorted(universe["ticker"]), period="6mo")
        closes = pd.DataFrame({t: f["Close"] for t, f in frames.items()}).sort_index()
        closes.index = closes.index.tz_localize(None)
        missed = memory.missed_opportunities(universe, closes, older[-1].stem.split("_")[1])
    card = memory.scorecard(root)
    proposal = memory.propose_weights(card)

    events = list(messages(args.logs))
    marks = performance.equity_marks(events)
    bench = yf.download(["SPY", "QQQ"], start="2026-09-01", auto_adjust=True, progress=False)["Close"]
    bench.index = bench.index.tz_localize(None).normalize()
    equity = marks["equity"] if len(marks) else pd.Series(dtype=float)
    reports = [performance.period_report(equity, bench, rule) if len(equity) else pd.DataFrame()
               for rule in ("D", "W-FRI", "ME")]
    fills = performance.fills_from_events(events)
    trades = performance.round_trips(fills)
    lessons = {"trades": 0}
    if trades:
        symbols = sorted({t["symbol"] for t in trades})
        closes = yf.download(symbols, start="2026-09-01", auto_adjust=False, progress=False)["Close"]
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(symbols[0])
        closes.index = closes.index.tz_localize(None)
        lessons = performance.trade_lessons(trades, closes)
    review = {"day": today, "kind": "trade_review", "scope": "legacy_log_summary_not_training_labels",
              "lessons": lessons, "limitations": "Unscoped archive fills can include manual activity; never used as supervised strategy labels."}
    review["id"] = "trade_review:" + learning.digest(review)
    learning.append(root, [review])
    expected = pd.read_csv(REFERENCE_RETURNS)["return"] if REFERENCE_RETURNS.exists() else None
    decay = (performance.decay_check(equity, bench["SPY"], expected) if len(equity)
             else {"status": "INSUFFICIENT_DATA", "reasons": []})
    counts: dict[str, int] = {}
    for row in reconcile(events):
        counts[row["status"]] = counts.get(row["status"], 0) + 1

    root.mkdir(parents=True, exist_ok=True)
    shadow_rows, shadow = stop_shadow.run(events)
    if shadow_rows:
        pd.DataFrame(shadow_rows).to_csv(root / "stop_shadow.csv", index=False, encoding="utf-8-sig")
    report = render(today, *reports, lessons, decay, card, proposal, counts)
    watched = source_watch.watch(root)
    learning_report["source_watch"] = watched
    diagnostics = forecast_diagnostics.audit(learning.read(root), datetime.now(timezone.utc).isoformat())
    (root / f"market_context_{today}.json").write_text(json.dumps(context, indent=2, allow_nan=False), encoding="utf-8")
    (root / f"forecast_diagnostics_{today}.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False), encoding="utf-8")
    learning_report["market_context"] = {k: v for k, v in context.items() if k not in {"features", "excluded"}}
    learning_report["forecast_diagnostics"] = diagnostics
    (root / f"learning_report_{today}.json").write_text(json.dumps(learning_report, indent=2, allow_nan=False), encoding="utf-8")
    report += "\n## מנוע למידה רציפה — מחקר בלבד\n```json\n" + json.dumps(learning_report, indent=1, ensure_ascii=False, allow_nan=False) + "\n```\n"
    report += ("\n## מעקב צל: עצירת הפסד רחבה יותר (לא משפיע על המסחר)\n```json\n"
               + json.dumps(shadow, indent=1) + "\n```\n")
    if missed:
        report += "\n## הזדמנויות שהוחמצו\n```json\n" + json.dumps(missed, indent=1) + "\n```\n"
    (root / f"report_{today}.md").write_text(report, encoding="utf-8")

    week = reports[1]
    summary = operator_summary(today, week, decay, card, shadow)
    print("delivered:", send_operator_alert("\n".join(summary), markdown=False))
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
