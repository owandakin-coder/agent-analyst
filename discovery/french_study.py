"""Long-history, survivorship-free test with Kenneth French's research portfolios.

The portfolios are built from CRSP, which keeps companies that were delisted or
went bankrupt (with their delisting returns). They are research portfolios, not
funds: trading costs are assumed below and capacity is ignored.

Files (https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html):
10_Portfolios_Prior_12_2_CSV.zip and 25_Portfolios_5x5_CSV.zip.

    python -m discovery.french_study <folder with the two zips> --out results/discovery
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from discovery import metrics

# Assumed trading cost per month: momentum turns over about a quarter of the book
# monthly; the size/value sorts rebalance once a year; mega caps barely move.
MONTHLY_COST = {"momentum": 0.0015, "small": 0.0006, "large": 0.0001}


def parse_monthly(text: str) -> pd.DataFrame:
    """The first monthly block (value weighted) as decimal returns."""
    rows, columns, started = [], None, False
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if columns is None:
            if line.startswith(",") and len(cells) > 5:
                columns = cells[1:]
            continue
        if len(cells[0]) == 6 and cells[0].isdigit():
            rows.append(cells)
            started = True
        elif started:
            break
    table = pd.DataFrame(rows, columns=["month"] + columns).set_index("month").astype(float)
    table = table.mask(table <= -99.0) / 100.0
    table.index = pd.PeriodIndex(table.index, freq="M").to_timestamp(how="end").normalize()
    return table


def load(folder: Path, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(folder / name) as bundle:
        data = bundle.read(bundle.infolist()[0])
    return parse_monthly(io.TextIOWrapper(io.BytesIO(data), encoding="latin-1").read())


def strategies(momentum: pd.DataFrame, size_value: pd.DataFrame) -> pd.DataFrame:
    large = size_value[["BIG LoBM", "ME5 BM2", "ME5 BM3", "ME5 BM4", "BIG HiBM"]].mean(axis=1)
    table = pd.DataFrame({
        "Momentum, strongest tenth": momentum["Hi PRIOR"] - MONTHLY_COST["momentum"],
        "Momentum, weakest tenth": momentum["Lo PRIOR"] - MONTHLY_COST["momentum"],
        "Small growth": size_value["SMALL LoBM"] - MONTHLY_COST["small"],
        "Small value": size_value["SMALL HiBM"] - MONTHLY_COST["small"],
        "Large growth": size_value["BIG LoBM"] - MONTHLY_COST["large"],
        "Large value": size_value["BIG HiBM"] - MONTHLY_COST["large"],
        "Large caps (5 portfolios, equal)": large - MONTHLY_COST["large"],
    }).dropna()
    table["50% large + 50% momentum"] = 0.5 * (table["Large caps (5 portfolios, equal)"]
                                               + table["Momentum, strongest tenth"])
    return table


def report(table: pd.DataFrame, index: pd.Series | None = None) -> dict:
    periods = {"full": (None, None), "since_1963": ("1963-07", None), "since_2000": ("2000-01", None),
               "since_2016": ("2016-01", None)}
    crises = {"1929-1932": ("1929-09", "1932-06"), "2000-2002": ("2000-03", "2002-09"),
              "2007-2009": ("2007-11", "2009-02"), "momentum crash 2009": ("2009-03", "2009-05"),
              "2022": ("2022-01", "2022-12")}
    if index is not None:
        table = table.join(index.rename("S&P 500 total return"))
        periods["since_1988_with_index"] = ("1988-02", None)
    result = {"periods": {}, "crises": {}}
    for label, (start, end) in periods.items():
        window = table.loc[start:end]
        if label == "since_1988_with_index":
            window = window.dropna()
        result["periods"][label] = {name: metrics.summary(window[name]) for name in window.columns
                                    if window[name].notna().sum() > 12}
    for label, (start, end) in crises.items():
        window = table.loc[start:end]
        result["crises"][label] = {name: float((1 + window[name]).prod() - 1) for name in window.columns
                                   if window[name].notna().all() and len(window)}
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/discovery"))
    args = parser.parse_args(argv)
    table = strategies(load(args.folder, "10_Portfolios_Prior_12_2_CSV.zip"),
                       load(args.folder, "25_Portfolios_5x5_CSV.zip"))
    import yfinance as yf

    index = yf.download("^SP500TR", start="1988-01-01", auto_adjust=False, progress=False,
                        multi_level_index=False)["Close"].resample("ME").last().pct_change().dropna()
    index.index = index.index.tz_localize(None).normalize()
    result = report(table, index)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "french_study.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for label, rows in result["periods"].items():
        print(f"\n[{label}]")
        for name, row in rows.items():
            print(f"{name:34} {row['from']}..{row['to']} CAGR {row['cagr']:6.1%} Sharpe {row['sharpe']:.2f} "
                  f"Sortino {row['sortino']:.2f} MaxDD {row['max_drawdown']:.1%} PF {row['profit_factor']:.2f}")
    for label, rows in result["crises"].items():
        print(label, {name: f"{value:+.0%}" for name, value in rows.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
