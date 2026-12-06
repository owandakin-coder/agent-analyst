"""Price/volume context for research snapshots; never an execution instruction."""
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from discovery.learning import stamp

VERSION = "market_context_v1"


def build(closes: pd.DataFrame, volumes: pd.DataFrame, asof: str) -> dict:
    now = stamp(asof)
    cutoff = now.astimezone(ZoneInfo("America/New_York")).date()
    prices = closes.copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
    if prices.index.has_duplicates or not prices.index.is_monotonic_increasing or prices.columns.has_duplicates:
        raise ValueError("Context prices require unique ordered dates and symbols")
    prices = prices[[d.date() < cutoff for d in prices.index]]
    volume = volumes.copy()
    volume.index = pd.DatetimeIndex(volume.index).tz_localize(None)
    if volume.index.has_duplicates or volume.columns.has_duplicates:
        raise ValueError("Context volumes require unique dates and symbols")
    volume = volume.reindex(prices.index)
    report = {"version": VERSION, "asof": now.isoformat(), "qualified": False,
              "execution_authority": False, "features": {}, "excluded": {},
              "scope": "observed_shortlist_not_full_market_or_actual_portfolio",
              "limitations": ["Adjusted daily prices/volumes may be revised; no intraday spread or impact estimate.",
                              "Correlations, beta and tail metrics are backward-looking estimates.",
                              "Equal-weight basket diagnostics do not describe account holdings."]}
    if prices.empty:
        return {**report, "status": "missing_prices"}
    last = prices.index[-1]
    report["last_bar"] = str(last.date())
    if cutoff - last.date() > timedelta(days=7):
        return {**report, "status": "stale_prices"}
    report["status"] = "observed"
    market = prices.get("SPY")
    report["benchmark_present"] = market is not None
    for ticker in prices.columns:
        if ticker == "SPY":
            continue
        s = prices[ticker].iloc[-201:]
        if len(s) < 201 or not np.isfinite(s).all() or (s <= 0).any():
            report["excluded"][ticker] = "incomplete_201_price_rows"
            continue
        r = s.pct_change(fill_method=None).dropna()
        downside = float(np.sqrt(np.mean(np.minimum(r.iloc[-63:], 0)**2)) * np.sqrt(252))
        long_vol = float(r.iloc[-126:].std())
        f = {"above_ma200": bool(s.iloc[-1] > s.iloc[-200:].mean()),
             "downside_volatility_63": downside,
             "volatility_ratio_20_126": float(r.iloc[-20:].std() / long_vol) if long_vol > 0 else None,
             "beta_126": None, "residual_momentum_63": None,
             "dollar_volume_median_20": None, "relative_volume_20_126": None}
        if market is not None:
            m = market.reindex(s.index)
            if np.isfinite(m).all() and (m > 0).all():
                mr = m.pct_change(fill_method=None).dropna().iloc[-126:]
                variance = float(mr.var())
                if variance > 1e-15:
                    beta = float(r.iloc[-126:].cov(mr) / variance)
                    f.update(beta_126=beta, residual_momentum_63=float(
                        s.iloc[-1] / s.iloc[-64] - 1 - beta * (m.iloc[-1] / m.iloc[-64] - 1)))
        if ticker in volume:
            v = volume[ticker].reindex(s.index).iloc[-126:]
            if len(v) == 126 and np.isfinite(v).all() and (v > 0).all():
                f["dollar_volume_median_20"] = float((v.iloc[-20:] * s.iloc[-20:]).median())
                f["relative_volume_20_126"] = float(v.iloc[-20:].mean() / v.mean())
        report["features"][ticker] = f
    names = sorted(report["features"])
    report["coverage"] = {"requested": len(prices.columns) - int("SPY" in prices), "valid": len(names)}
    report["shortlist_breadth_above_ma200"] = float(np.mean([report["features"][t]["above_ma200"] for t in names])) if names else None
    report["basket"] = {"status": "insufficient_symbols"}
    if len(names) >= 3:
        returns = prices[names].iloc[-127:].pct_change(fill_method=None).iloc[1:]
        covariance = returns.cov().to_numpy()
        w = np.repeat(1 / len(names), len(names))
        independent = float(np.sum(w**2 * np.diag(covariance)))
        variance = float(w @ covariance @ w)
        basket = returns.mean(axis=1)
        q = float(basket.quantile(.05))
        corr = returns.corr().to_numpy()
        pair_corr = corr[np.triu_indices(len(names), 1)]
        report["basket"] = {"status": "observed", "symbols": len(names),
                            "annualized_volatility": float(np.sqrt(max(0, variance) * 252)),
                            "correlation_variance_multiplier": variance / independent if independent > 0 else None,
                            "mean_pair_correlation": float(np.nanmean(pair_corr)) if np.isfinite(pair_corr).any() else None,
                            "historical_daily_tail_loss_95": float(-basket[basket <= q].mean()),
                            "tail_observations": int((basket <= q).sum()), "daily_rows": len(basket)}
    return report
