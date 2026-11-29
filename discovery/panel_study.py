"""Stock-level strategies and the learning model on the monthly panel.

Every decision at the end of month t uses data up to t only; it earns the return
of month t+1. The learning model is refitted once a year on months whose
outcomes were already known (walk-forward), and is compared with plain momentum
on the same out-of-sample months.

    python -m discovery.panel_study --out results/discovery   (needs Alpaca keys)
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from discovery import metrics

COST_LIQUID, COST_OTHER = 0.0010, 0.0030      # one way: spread, slippage, fees
LIQUID_MONTHLY_DOLLARS = 1e9
FEATURES = ["mom_1", "mom_3", "mom_6", "mom_12_1", "vol_12", "from_high", "above_trend", "size"]
MIN_TRAIN_MONTHS = 36


def features(panel: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    close = panel["close"]
    returns = close.pct_change(fill_method=None)
    return {
        "mom_1": close / close.shift(1) - 1,
        "mom_3": close / close.shift(3) - 1,
        "mom_6": close / close.shift(6) - 1,
        "mom_12_1": close.shift(1) / close.shift(12) - 1,
        "vol_12": returns.rolling(12, min_periods=10).std(),
        "from_high": close / close.rolling(12, min_periods=10).max() - 1,
        "above_trend": close / close.rolling(10, min_periods=10).mean() - 1,
        "size": np.log(panel["dollar_volume"].where(panel["dollar_volume"] > 0)),
    }


def long_table(panel: dict, values: dict) -> pd.DataFrame:
    """One row per (month, tradable security) with every feature known."""
    mask = panel["tradable"] & values["mom_12_1"].notna() & values["vol_12"].notna()
    columns = {name: frame.where(mask).stack() for name, frame in values.items()}
    table = pd.DataFrame(columns).dropna(subset=["mom_12_1", "vol_12"])
    table.index.names = ["month", "security"]
    table["forward"] = panel["forward"].stack().reindex(table.index)
    table["dollar_volume"] = panel["dollar_volume"].stack().reindex(table.index)
    # Features as cross-sectional percentiles: comparable across market regimes.
    for name in FEATURES:
        # A gap in the data (no raw bar, a missing month) counts as average.
        table[f"x_{name}"] = table.groupby(level="month")[name].rank(pct=True).fillna(0.5)
    table["target"] = table.groupby(level="month")["forward"].rank(pct=True)
    return table


def weights_from_scores(scores: pd.Series, top: int, trend: pd.Series | None = None) -> pd.DataFrame:
    """Equal weight in the `top` highest scores of each month; with `trend`, a name
    below its own trend leaves its slot in cash."""
    rows = {}
    for month, group in scores.dropna().groupby(level="month"):
        chosen = group.droplevel("month").nlargest(top)
        weight = pd.Series(1.0 / top, index=chosen.index)
        if trend is not None:
            weight = weight.where(trend.loc[month].reindex(chosen.index) > 0, 0.0)
        rows[month] = weight
    return pd.DataFrame(rows).T.fillna(0.0).sort_index()


def overlapping(weights: pd.DataFrame, holding: int) -> pd.DataFrame:
    """Holding each month's picks for `holding` months (overlapping tranches)."""
    return weights.rolling(holding, min_periods=1).sum() / holding if holding > 1 else weights


def portfolio_returns(weights: pd.DataFrame, panel: dict) -> tuple[pd.Series, float]:
    """Net monthly returns (dated at the month earned) and average yearly turnover."""
    forward = panel["forward"].reindex(index=weights.index, columns=weights.columns)
    dollars = panel["dollar_volume"].reindex(index=weights.index, columns=weights.columns)
    gross = (weights * forward.fillna(0.0)).sum(axis=1)
    # Weights drift with prices before the next rebalance.
    drifted = weights * (1 + forward.fillna(0.0))
    drifted = drifted.div((1 + gross).replace(0, np.nan), axis=0)
    change = (weights - drifted.shift(1).fillna(0.0)).abs()
    rate = pd.DataFrame(np.where(dollars >= LIQUID_MONTHLY_DOLLARS, COST_LIQUID, COST_OTHER),
                        index=weights.index, columns=weights.columns)
    cost = (change * rate).sum(axis=1)
    net = gross - cost
    net = net.iloc[:-1]                          # the last month has no outcome yet
    net.index = (net.index + 1).to_timestamp(how="end").normalize()
    return net, float(change.sum(axis=1).mean() * 12 / 2)


def profit_factor_by_holding(weights: pd.DataFrame, panel: dict) -> dict:
    """Win rate and profit factor over individual (security, month) positions."""
    forward = panel["forward"].reindex(index=weights.index, columns=weights.columns)
    pnl = (weights * forward).where(weights > 0).stack().dropna()   # held positions with an outcome
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return {"positions": int(len(pnl)), "position_win_rate": float((pnl > 0).mean()) if len(pnl) else None,
            "position_profit_factor": float(gains / losses) if losses > 0 else None}


def walk_forward_predictions(table: pd.DataFrame, make_model, horizon_target: str = "target",
                             embargo: int = 1, classify: bool = False) -> pd.Series:
    """Predictions for each month from a model fitted on strictly earlier outcomes."""
    columns = [f"x_{f}" for f in FEATURES]
    months = table.index.get_level_values("month").unique().sort_values()
    pieces, model = [], None
    for i, month in enumerate(months):
        if i < MIN_TRAIN_MONTHS:
            continue
        if model is None or month.month == 1:
            last_known = month - (embargo + 1)       # its forward return ended before `month`
            train = table[table.index.get_level_values("month") <= last_known].dropna(subset=[horizon_target])
            y = (train[horizon_target] > 0.5).astype(int) if classify else train[horizon_target]
            model = make_model().fit(train[columns], y)
        current = table.xs(month, level="month", drop_level=False)
        output = model.predict_proba(current[columns])[:, 1] if classify else model.predict(current[columns])
        pieces.append(pd.Series(output, index=current.index))
    return pd.concat(pieces) if pieces else pd.Series(dtype=float)


def information_coefficient(scores: pd.Series, table: pd.DataFrame) -> dict:
    """Monthly rank correlation between a score and the next month's return."""
    joined = pd.concat([scores.rename("score"), table["forward"]], axis=1).dropna()
    values = pd.Series({m: spearmanr(g["score"], g["forward"]).statistic
                        for m, g in joined.groupby(level="month") if len(g) > 30}).dropna()
    if len(values) < 12:
        return {"months": int(len(values))}
    return {"months": int(len(values)), "mean_ic": float(values.mean()),
            "t_stat": float(values.mean() / values.std() * np.sqrt(len(values))),
            "positive": float((values > 0).mean()),
            "by_year": {str(y): float(v) for y, v in values.groupby(values.index.year).mean().items()}}


def calibration(probability: pd.Series, table: pd.DataFrame) -> dict:
    """Do the predicted chances of beating the median stock come true?"""
    joined = pd.concat([probability.rename("p"), table["target"]], axis=1).dropna()
    outcome = (joined["target"] > 0.5).astype(float)
    buckets = pd.qcut(joined["p"], 5, labels=False, duplicates="drop")
    return {"samples": int(len(joined)), "brier": float(((joined["p"] - outcome) ** 2).mean()),
            "brier_no_skill": float(((outcome.mean() - outcome) ** 2).mean()),
            "buckets": [{"predicted": float(joined["p"][buckets == b].mean()),
                         "actual": float(outcome[buckets == b].mean())} for b in sorted(buckets.dropna().unique())]}


def study(panel: dict, benchmarks: pd.DataFrame, top: int = 30) -> dict:
    values = features(panel)
    table = long_table(panel, values)
    boost = lambda: HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,  # noqa: E731
                                                  min_samples_leaf=500, random_state=7)
    classifier = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,  # noqa: E731
                                                        min_samples_leaf=500, random_state=7)
    predictions = {
        "model boosting": walk_forward_predictions(table, boost),
        "model ridge": walk_forward_predictions(table, lambda: Ridge(alpha=10.0)),
    }
    probability = walk_forward_predictions(table, classifier, classify=True)
    oos = predictions["model boosting"].index
    rules = {
        "momentum 12-1": table["x_mom_12_1"],
        "momentum 6m": table["x_mom_6"],
        "low volatility": 1 - table["x_vol_12"],
        "momentum / volatility": table["x_mom_12_1"] + (1 - table["x_vol_12"]),
        "model probability": probability,
        **predictions,
    }
    trend = values["above_trend"]
    portfolios = {name: weights_from_scores(score, top) for name, score in rules.items()}
    portfolios["momentum 6m + trend (like live)"] = weights_from_scores(rules["momentum 6m"], top, trend)
    equal = pd.Series(1.0, index=table.index)
    equal = equal / equal.groupby(level="month").transform("size")
    portfolios["all tradable, equal weight"] = equal.unstack("security").fillna(0.0).sort_index()

    start = oos.get_level_values("month").min()
    returns, rows = {}, {}
    for name, weights in portfolios.items():
        weights = weights[weights.index >= start]
        net, turnover = portfolio_returns(weights, panel)
        returns[name] = net
        rows[name] = {"turnover_per_year": turnover, **profit_factor_by_holding(weights, panel)}
    returns = pd.DataFrame(returns)
    bench = benchmarks.reindex(returns.index)
    returns = returns.join(bench)
    returns["50% SPY + 50% momentum"] = 0.5 * returns["SPY"] + 0.5 * returns["momentum 12-1"]
    excess = [metrics.summary((returns[n] - returns["SPY"]).dropna()).get("sharpe", 0.0)
              for n in returns.columns if n not in ("SPY", "QQQ")]
    for name in returns.columns:
        row = rows.setdefault(name, {})
        row.update(metrics.summary(returns[name]))
        if name != "SPY":
            row["vs_spy"] = metrics.alpha_vs(returns[name], returns["SPY"])
            row["deflated_sharpe_vs_spy"] = metrics.deflated_sharpe(
                (returns[name] - returns["SPY"]).dropna(), len(excess), float(np.std(excess)))

    horizons = {}
    for name in ("momentum 12-1", "model boosting"):
        for holding in (1, 3, 6, 12):
            weights = overlapping(weights_from_scores(rules[name], top), holding)
            net, turnover = portfolio_returns(weights[weights.index >= start], panel)
            horizons[f"{name}, hold {holding}m"] = {**metrics.summary(net), "turnover_per_year": turnover}

    # How much the result would be flattered by looking only at today's survivors.
    last = panel["close"].apply(pd.Series.last_valid_index)
    survivors = last[last == panel["close"].index[-1]].index
    only = table[table.index.get_level_values("security").isin(survivors)]
    survivor_net, _ = portfolio_returns(
        (lambda w: w[w.index >= start])(weights_from_scores(only["x_mom_12_1"], top)), panel)
    delisting = {}
    for assumed in (0.0, -0.30, -1.0):
        stopped = panel["forward"].copy()
        for security, month in last.items():
            if month is not None and month < panel["close"].index[-1]:
                stopped.loc[month, security] = assumed
        weights = portfolios["momentum 12-1"]
        net, _ = portfolio_returns(weights[weights.index >= start], {**panel, "forward": stopped})
        delisting[str(assumed)] = metrics.summary(net).get("cagr")

    in_period = table[table.index.get_level_values("month") >= start]
    ic = {name: information_coefficient(score.reindex(in_period.index), in_period) for name, score in rules.items()}
    return {
        "out_of_sample_from": str(start), "holdings": top, "strategies": rows, "horizons": horizons,
        "information_coefficient": ic, "calibration": calibration(probability, in_period),
        "survivors_only_momentum_cagr": metrics.summary(survivor_net).get("cagr"),
        "momentum_cagr_by_delisting_return": delisting,
        "monthly_returns": returns,
    }


def promotion_decision(result: dict) -> dict:
    """Champion/challenger gate: the model replaces the momentum rule only if it is
    better after costs on every count. Passing still needs the owner's approval."""
    champion, challenger = result["strategies"]["momentum 12-1"], result["strategies"]["model boosting"]
    ic = result["information_coefficient"]["model boosting"]
    checks = {
        "higher_net_cagr_than_momentum": challenger["cagr"] > champion["cagr"],
        "higher_sharpe_than_momentum": challenger["sharpe"] > champion["sharpe"],
        "higher_sharpe_than_spy": challenger["sharpe"] > result["strategies"]["SPY"]["sharpe"],
        "drawdown_not_worse_than_momentum": challenger["max_drawdown"] <= champion["max_drawdown"],
        "ic_t_stat_above_2": ic.get("t_stat", 0) > 2,
        "deflated_sharpe_above_0.95": (challenger.get("deflated_sharpe_vs_spy") or 0) > 0.95,
        "calibration_beats_no_skill": result["calibration"]["brier"] < result["calibration"]["brier_no_skill"],
    }
    return {"promote": all(checks.values()), "checks": checks, "requires_owner_approval": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/discovery"))
    parser.add_argument("--top", type=int, default=30)
    parser.add_argument("--cache", type=Path, help="keep the downloaded panel here and reuse it the same day")
    parser.add_argument("--survivors", type=Path,
                        help="universe CSV from run_scan: test today's companies from Yahoo (biased)")
    args = parser.parse_args()

    import yfinance as yf

    from discovery import panel as source

    if args.survivors:
        tickers = sorted(pd.read_csv(args.survivors)["ticker"].dropna().astype(str))
        panel, coverage = source.build_survivors(tickers)
    else:
        cached = args.cache / f"panel_{date.today().isoformat()}.pkl" if args.cache else None
        if cached and cached.exists():
            panel, coverage = pd.read_pickle(cached)
        else:
            panel, coverage = source.build()
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                pd.to_pickle((panel, coverage), cached)
    print("coverage", json.dumps(coverage), flush=True)
    prices = yf.download(["SPY", "QQQ"], start="2012-12-01", auto_adjust=True, progress=False)["Close"]
    benchmarks = prices.resample("ME").last().pct_change().dropna()
    benchmarks.index = benchmarks.index.normalize()
    result = study(panel, benchmarks, args.top)
    returns = result.pop("monthly_returns")
    result["coverage"] = coverage
    result["promotion"] = promotion_decision(result)
    result["generated"] = date.today().isoformat()
    fx = yf.download("ILS=X", start="2012-12-01", auto_adjust=False, progress=False)["Close"].squeeze()
    fx_return = fx.resample("ME").last().pct_change()
    fx_return.index = fx_return.index.normalize()
    complete = returns.dropna()
    in_ils = (1 + complete).mul(1 + fx_return.reindex(complete.index).fillna(0.0), axis=0) - 1
    active = {name: name not in ("SPY", "QQQ") for name in in_ils.columns}
    result["simulation_ils"] = {str(m): metrics.simulate_investor(in_ils, active=active, months=m) for m in (60, 120)}
    args.out.mkdir(parents=True, exist_ok=True)
    name = "survivors" if args.survivors else "panel"
    (args.out / f"{name}_study.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    returns.to_csv(args.out / f"{name}_strategy_monthly_returns.csv", encoding="utf-8-sig")
    print(json.dumps(result, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
