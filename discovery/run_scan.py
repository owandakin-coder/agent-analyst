"""Scans US listed companies and writes the ranked research shortlist.

    python -m discovery.run_scan --out results/discovery
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from discovery import news, sec_data
from discovery.screener import (exclusion_reasons, fundamental_features, growth_candidates, primary_listings, rank,
                                technicals, themes_for)

CHUNK = 150


def download_prices(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    """{ticker: frame with Close and Volume} from Yahoo, in chunks with one retry."""
    import yfinance as yf

    frames: dict[str, pd.DataFrame] = {}
    pending = list(tickers)
    for attempt in range(2):
        missing = []
        for start in range(0, len(pending), CHUNK):
            chunk = pending[start:start + CHUNK]
            try:
                data = yf.download(chunk, period=period, auto_adjust=True, progress=False,
                                   group_by="ticker", threads=True)
            except Exception as exc:
                print(f"price chunk failed: {type(exc).__name__}", flush=True)
                missing += chunk
                continue
            for ticker in chunk:
                try:
                    frame = data[ticker][["Close", "Volume"]].dropna(subset=["Close"])
                except KeyError:
                    missing.append(ticker)
                    continue
                if frame.empty:
                    missing.append(ticker)
                else:
                    frames[ticker] = frame
            print(f"prices {min(start + CHUNK, len(pending))}/{len(pending)} ok={len(frames)}", flush=True)
        pending = missing
        if not pending:
            break
        time.sleep(30)
    return frames


def descriptions(tickers: list[str], cache: Path) -> dict[str, str]:
    """Business descriptions, used only for theme words; kept between runs."""
    import yfinance as yf

    path = cache / "descriptions.json"
    found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    missing = [t for t in tickers if not found.get(t)]
    for n, ticker in enumerate(missing, 1):
        try:
            found[ticker] = yf.Ticker(ticker).info.get("longBusinessSummary", "") or ""
        except Exception:
            found[ticker] = ""
        if n % 200 == 0 or n == len(missing):
            cache.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(found), encoding="utf-8")
            print(f"descriptions {n}/{len(missing)}", flush=True)
    return found


def cached_prices(tickers: list[str], cache: Path, today: date) -> dict[str, pd.DataFrame]:
    path = cache / f"prices_{today.isoformat()}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    frames = download_prices(tickers)
    cache.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(frames, path)
    return frames


def build(out: Path, cache: Path, news_top: int = 60) -> dict:
    today = date.today()
    out.mkdir(parents=True, exist_ok=True)
    facts = sec_data.fundamentals(today, cache)
    print(f"SEC fundamentals for {len(facts)} filers", flush=True)
    # Only companies large enough to matter need a profile request.
    candidates = facts[facts["assets"].fillna(0) > 50e6].index.tolist()
    listed = primary_listings(sec_data.profiles(candidates, cache))
    print(f"listed on a main exchange: {len(listed)}", flush=True)
    prices = cached_prices(sorted(listed["ticker"]), cache, today)
    rows = []
    for record in listed.to_dict("records"):
        frame = prices.get(record["ticker"])
        if frame is None:
            continue
        features = technicals(frame["Close"], frame["Volume"])
        if features:
            rows.append({**record, **features})
    table = pd.DataFrame(rows).join(facts, on="cik")
    table = fundamental_features(table)
    table["excluded"] = [";".join(exclusion_reasons(r)) for r in table.to_dict("records")]
    passed = rank(table[table["excluded"] == ""])

    # Themes: industry codes for everyone, description words for those that passed.
    by_theme_words = descriptions(passed["ticker"].tolist(), cache)
    for frame in (table, passed):
        frame["themes"] = [";".join(themes_for(r["sic"], f"{r['name']} {r['industry']} {by_theme_words.get(r['ticker'], '')}"))
                           for r in frame[["ticker", "sic", "name", "industry"]].to_dict("records")]
    headline_scores = news.headline_signals(passed.head(news_top)["ticker"].tolist())
    for key in ("headlines", "headline_tone"):
        passed[key] = passed["ticker"].map(lambda t, k=key: headline_scores.get(t, {}).get(k))
    passed["headline_items"] = passed["ticker"].map(lambda t: json.dumps(headline_scores.get(t, {}).get("headline_items", [])))
    passed["snapshot_available_at"] = datetime.now(timezone.utc).isoformat()
    passed["source_provenance"] = "SEC current XBRL frames/submissions + Yahoo adjusted prices/news; current snapshot only"

    stamp = today.isoformat()
    previous = sorted(p for p in out.glob("ranking_*.csv") if p.stem.split("_")[1] < stamp)
    if previous:
        old = pd.read_csv(previous[-1])[["ticker", "rank"]].rename(columns={"rank": "previous_rank"})
        passed = passed.merge(old, on="ticker", how="left")
        passed["rank_change"] = passed["previous_rank"] - passed["rank"]
    passed.drop(columns=["tickers", "exchanges"]).to_csv(out / f"ranking_{stamp}.csv", index=False, encoding="utf-8-sig")
    growth = growth_candidates(passed)
    growth.drop(columns=["tickers", "exchanges"]).to_csv(
        out / f"growth_small_mid_{stamp}.csv", index=False, encoding="utf-8-sig")
    themed = passed.assign(theme=passed["themes"].str.split(";")).explode("theme")
    themed = themed[themed["theme"] != ""].sort_values(["theme", "rank"]).groupby("theme").head(10)
    themed[["theme", "rank", "ticker", "name", "market_cap", "ret_12_1", "revenue_growth", "operating_margin",
            "price_to_sales", "volatility", "max_drawdown_1y", "dilution"]].to_csv(
        out / f"themes_{stamp}.csv", index=False, encoding="utf-8-sig")
    table[["ticker", "name", "excluded", "market_cap", "dollar_volume", "themes"]].to_csv(
        out / f"universe_{stamp}.csv", index=False, encoding="utf-8-sig")

    reasons = pd.Series([r for text in table["excluded"] for r in text.split(";") if r])
    summary = {
        "date": stamp, "filers": int(len(facts)), "listed": int(len(listed)), "with_prices": int(len(table)),
        "passed": int(len(passed)), "growth_small_mid": int(len(growth)),
        "excluded_reasons": reasons.value_counts().to_dict(),
        "themes_passed": pd.Series([t for text in passed["themes"] for t in text.split(";") if t])
        .value_counts().to_dict(),
        "by_size_passed": {
            "small_0.3_2bn": int((passed["market_cap"] < 2e9).sum()),
            "mid_2_10bn": int(passed["market_cap"].between(2e9, 10e9, inclusive="left").sum()),
            "large_10bn_up": int((passed["market_cap"] >= 10e9).sum())},
        "median_volatility_passed": float(np.nanmedian(passed["volatility"])),
    }
    (out / f"summary_{stamp}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/discovery"))
    parser.add_argument("--cache", type=Path, default=Path("cache/discovery"))
    args = parser.parse_args()
    print(json.dumps(build(args.out, args.cache), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
