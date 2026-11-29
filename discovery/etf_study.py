"""Compares investable strategies built from ETFs.

An ETF's own history already contains the companies that failed inside it, so
these comparisons carry no survivorship bias at the stock level. (Choosing which
ETFs to study is still done with hindsight.)

    python -m discovery.etf_study --out results/discovery
"""
from __future__ import annotations

import argparse
import itertools
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from discovery import metrics

ETFS = ["SPY", "QQQ", "VUG", "IWO", "MTUM", "PDP", "IJH", "IWM", "EFA", "BIL"]
TRADE_COST = 0.0005        # one-way spread plus fee on a liquid ETF
ROTATION = ["SPY", "QQQ", "IWM", "EFA"]
GRID = list(itertools.product((3, 6, 12), (1, 2), (False, True)))   # lookback, holdings, trend filter


def monthly_prices(tickers=ETFS, start: str = "1999-01-01") -> pd.DataFrame:
    import yfinance as yf

    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    monthly = data.resample("ME").last()
    if monthly.index[-1].date() > date.today():   # drop the unfinished month
        monthly = monthly.iloc[:-1]
    return monthly


def net_returns(weights: pd.DataFrame, returns: pd.DataFrame, cash: pd.Series, cost: float = TRADE_COST) -> pd.Series:
    """Month t+1 return of weights decided at the end of month t, after trading costs."""
    decided = weights.reindex(columns=returns.columns).fillna(0.0).reindex(returns.index)
    held = decided.shift(1).dropna(how="all").fillna(0.0)   # months the strategy exists
    invested = held.sum(axis=1)
    gross = ((held * returns.reindex(held.index).fillna(0.0)).sum(axis=1)
             + (1 - invested) * cash.reindex(held.index).fillna(0.0))
    turnover = held.diff().abs().sum(axis=1)
    if len(turnover):
        turnover.iloc[0] = held.iloc[0].abs().sum()   # entering costs too
    return gross - turnover * cost


def hold(prices: pd.DataFrame, mix: dict[str, float]) -> pd.DataFrame:
    """Fixed weights, rebalanced monthly, from the first month all legs exist."""
    available = prices[list(mix)].notna().all(axis=1)
    weights = pd.DataFrame(0.0, index=prices.index[available], columns=prices.columns)
    for ticker, weight in mix.items():
        weights[ticker] = weight
    return weights


def trend_filter(prices: pd.DataFrame, ticker: str, window: int = 10) -> pd.DataFrame:
    """In the ETF while it closes above its `window`-month average, otherwise cash."""
    series = prices[ticker].dropna()
    signal = (series > series.rolling(window).mean()).astype(float)[window - 1:]
    weights = pd.DataFrame(0.0, index=signal.index, columns=prices.columns)
    weights[ticker] = signal
    return weights


def vol_target(prices: pd.DataFrame, ticker: str, target: float = 0.12, window: int = 6) -> pd.DataFrame:
    """Exposure = target / recent volatility, capped at 100%: no borrowing."""
    returns = prices[ticker].dropna().pct_change()
    realised = returns.rolling(window).std() * np.sqrt(12)
    exposure = (target / realised).clip(upper=1.0).dropna()
    weights = pd.DataFrame(0.0, index=exposure.index, columns=prices.columns)
    weights[ticker] = exposure
    return weights


def rotation(prices: pd.DataFrame, lookback: int, holdings: int, filtered: bool) -> pd.DataFrame:
    """The strongest `holdings` ETFs by `lookback`-month return; with the filter,
    a leg whose return is negative goes to cash."""
    legs = prices[ROTATION].dropna()
    strength = (legs / legs.shift(lookback) - 1).dropna()
    weights = pd.DataFrame(0.0, index=strength.index, columns=prices.columns)
    for stamp, row in strength.iterrows():
        for ticker in row.nlargest(holdings).index:
            if not filtered or row[ticker] > 0:
                weights.loc[stamp, ticker] = 1.0 / holdings
    return weights


def walk_forward(candidates: dict[str, pd.Series], train: int = 60, step: int = 12) -> tuple[pd.Series, list[dict]]:
    """Each year uses the candidate with the best Sharpe over the previous `train`
    months only. Returns the out-of-sample series and what was picked."""
    table = pd.DataFrame(candidates).dropna()
    pieces, picks = [], []
    for start in range(train, len(table), step):
        past = table.iloc[start - train:start]
        scores = past.mean() / past.std().replace(0, np.nan)
        best = scores.idxmax()
        future = table[best].iloc[start:start + step]
        pieces.append(future)
        picks.append({"from": str(future.index[0])[:7], "picked": best,
                      "train_sharpe": float(scores[best] * np.sqrt(12)),
                      "next_sharpe": float(future.mean() / future.std() * np.sqrt(12)) if future.std() > 0 else 0.0})
    return (pd.concat(pieces) if pieces else pd.Series(dtype=float)), picks


def build_strategies(prices: pd.DataFrame) -> tuple[dict[str, pd.Series], dict[str, pd.Series], list[dict]]:
    returns = prices.pct_change(fill_method=None)
    cash = returns["BIL"].fillna(0.0)   # T-bill ETF; zero before it existed
    run = lambda w, cost=TRADE_COST: net_returns(w, returns, cash, cost)  # noqa: E731
    named = {
        "SPY (index)": run(hold(prices, {"SPY": 1.0})),
        "QQQ (index)": run(hold(prices, {"QQQ": 1.0})),
        "Growth large (VUG)": run(hold(prices, {"VUG": 1.0})),
        "Growth small (IWO)": run(hold(prices, {"IWO": 1.0})),
        "Momentum large (MTUM)": run(hold(prices, {"MTUM": 1.0})),
        "Momentum (PDP)": run(hold(prices, {"PDP": 1.0})),
        "Mid cap (IJH)": run(hold(prices, {"IJH": 1.0})),
        "Mix index+growth+momentum": run(hold(prices, {"SPY": 1 / 3, "VUG": 1 / 3, "PDP": 1 / 3})),
        "Core 50% SPY + 50% rotation": None,
        "SPY trend filter": run(trend_filter(prices, "SPY")),
        "QQQ trend filter": run(trend_filter(prices, "QQQ")),
        "SPY volatility target": run(vol_target(prices, "SPY")),
        "QQQ volatility target": run(vol_target(prices, "QQQ")),
    }
    grid = {f"rotation L{l} N{n} {'filter' if f else 'always'}": run(rotation(prices, l, n, f)) for l, n, f in GRID}
    forward, picks = walk_forward(grid)
    named["Rotation walk-forward"] = forward
    named["Core 50% SPY + 50% rotation"] = (0.5 * named["SPY (index)"] + 0.5 * forward).dropna()
    return named, grid, picks


def study(out: Path) -> dict:
    import yfinance as yf

    prices = monthly_prices()
    named, grid, picks = build_strategies(prices)
    fx = yf.download("ILS=X", start="2003-12-01", auto_adjust=False, progress=False)["Close"].squeeze()
    fx_return = fx.resample("ME").last().pct_change()
    common = pd.DataFrame(named).dropna()
    spy = named["SPY (index)"]
    # Skill is measured on the return above the index: owning the market is not skill.
    excess = [metrics.summary((s - spy.reindex(s.index)).dropna()).get("sharpe", 0.0)
              for n, s in {**grid, **named}.items() if n != "SPY (index)"]
    trial_std = float(np.std(excess))
    trials = len(excess)
    table = {}
    for name, series in named.items():
        is_index = name == "SPY (index)"
        table[name] = {"full": metrics.summary(series), "common": metrics.summary(common[name]),
                       "vs_spy": {} if is_index else metrics.alpha_vs(common[name], spy.loc[common.index]),
                       "deflated_sharpe_vs_spy": None if is_index else metrics.deflated_sharpe(
                           common[name] - spy.loc[common.index], trials, trial_std),
                       "halves": [metrics.summary(common[name].iloc[:len(common) // 2]).get("sharpe"),
                                  metrics.summary(common[name].iloc[len(common) // 2:]).get("sharpe")]}
    stress = {label: {n: float((1 + s.loc[a:b]).prod() - 1) for n, s in named.items() if len(s.loc[:a])}
              for label, a, b in (("2008", "2008-01", "2008-12"), ("2020 Q1", "2020-01", "2020-03"),
                                  ("2022", "2022-01", "2022-12"))}
    # A second, longer sample that contains 2008 (drops the youngest ETF).
    long_sample = pd.DataFrame({n: s for n, s in named.items() if n != "Momentum large (MTUM)"}).dropna()
    simulations = {}
    for label, sample in (("recent", common), ("with_2008", long_sample)):
        in_ils = (1 + sample).mul(1 + fx_return.reindex(sample.index).fillna(0.0), axis=0) - 1
        active = {n: not n.endswith(")") for n in sample.columns}   # "(…)" = buy and hold
        for months in (60, 120):
            simulations[f"{label}_{months}"] = metrics.simulate_investor(in_ils, active=active, months=months)
    long_table = {n: metrics.summary(long_sample[n]) for n in long_sample.columns}
    result = {"generated": date.today().isoformat(), "trade_cost_one_way": TRADE_COST, "trials": trials,
              "common_period": [str(common.index[0])[:7], str(common.index[-1])[:7]],
              "strategies": table, "long_sample": long_table, "stress": stress,
              "walk_forward_picks": picks, "simulation_ils": simulations}
    out.mkdir(parents=True, exist_ok=True)
    (out / "etf_study.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    pd.DataFrame(named).to_csv(out / "etf_strategy_monthly_returns.csv", encoding="utf-8-sig")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/discovery"))
    result = study(parser.parse_args().out)
    print("common period", result["common_period"])
    print(f"{'strategy':32} {'CAGR':>6} {'Shrp':>5} {'Sort':>5} {'MaxDD':>6} {'PF':>5} {'alpha':>6} {'t':>5} {'DSR':>5} halves")
    for name, row in result["strategies"].items():
        c, a = row["common"], row["vs_spy"]
        print(f"{name:32} {c['cagr']:6.1%} {c['sharpe']:5.2f} {c['sortino']:5.2f} {c['max_drawdown']:6.1%} "
              f"{c['profit_factor']:5.2f} {a.get('alpha_annual', 0):6.1%} {a.get('alpha_t', 0):5.2f} "
              f"{row['deflated_sharpe_vs_spy'] or 0:5.2f} {row['halves'][0]:.2f}/{row['halves'][1]:.2f}")
    print("\nfull history:")
    for name, row in result["strategies"].items():
        c = row["full"]
        print(f"{name:32} {c.get('from')} CAGR {c['cagr']:6.1%} Sharpe {c['sharpe']:.2f} MaxDD {c['max_drawdown']:.1%}")
    print("\nstress", json.dumps({k: {n: round(v, 3) for n, v in d.items()} for k, d in result["stress"].items()}))
    print("\nsample with 2008:")
    for name, c in result["long_sample"].items():
        print(f"{name:32} {c['from']} CAGR {c['cagr']:6.1%} Sharpe {c['sharpe']:.2f} Sortino {c['sortino']:.2f} "
              f"MaxDD {c['max_drawdown']:.1%} PF {c['profit_factor']:.2f}")
    for key, sim in result["simulation_ils"].items():
        print(f"\nILS, 1000 a month, {key}, sample {sim['from']}..{sim['to']}")
        for name, s in sim["strategies"].items():
            print(f"{name:32} p10 {s['p10']:9,.0f} p50 {s['p50']:9,.0f} p90 {s['p90']:9,.0f} loss {s['p_loss']:5.1%} "
                  f"100k {s['p_reach_100000']:6.1%} 250k {s['p_reach_250000']:6.1%} "
                  f"500k {s['p_reach_500000']:.2%} 1M {s['p_reach_1000000']:.3%}")
    print("\nwalk-forward picks", json.dumps(result["walk_forward_picks"][-6:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
