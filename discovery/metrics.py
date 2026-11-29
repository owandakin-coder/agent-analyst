"""Performance statistics of monthly return series, and the investor simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

TARGETS_ILS = (100_000, 250_000, 500_000, 1_000_000)


def summary(returns: pd.Series, risk_free: float = 0.0) -> dict:
    """CAGR, Sharpe, Sortino, max drawdown and profit factor of monthly returns."""
    r = returns.dropna()
    if len(r) < 12:
        return {"months": int(len(r))}
    equity = pd.concat([pd.Series([1.0]), (1 + r).cumprod()])
    excess = r - risk_free / 12
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    return {
        "months": int(len(r)), "from": str(r.index[0])[:7], "to": str(r.index[-1])[:7],
        "total": float(equity.iloc[-1] - 1),
        "cagr": float(equity.iloc[-1] ** (12 / len(r)) - 1),
        "volatility": float(r.std() * np.sqrt(12)),
        "sharpe": float(excess.mean() / r.std() * np.sqrt(12)) if r.std() > 0 else 0.0,
        "sortino": float(excess.mean() / downside * np.sqrt(12)) if downside > 0 else 0.0,
        "max_drawdown": float((1 - equity / equity.cummax()).max()),
        "profit_factor": float(gains / losses) if losses > 0 else None,
        "positive_months": float((r > 0).mean()), "worst_month": float(r.min()),
    }


def deflated_sharpe(returns: pd.Series, trials: int, trial_sharpe_std: float) -> float:
    """Probability that the Sharpe ratio beats the best expected from `trials`
    strategies with no skill (Bailey and Lopez de Prado, 2014). Monthly units.
    """
    r = returns.dropna()
    if len(r) < 24 or r.std() == 0:
        return float("nan")
    sharpe = r.mean() / r.std()
    spread = trial_sharpe_std / np.sqrt(12)
    gamma = 0.5772156649
    n = max(trials, 2)
    benchmark = spread * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * np.e)))
    skew, kurt = float(r.skew()), float(r.kurt()) + 3.0
    denominator = np.sqrt(max(1 - skew * sharpe + (kurt - 1) / 4 * sharpe ** 2, 1e-9))
    return float(norm.cdf((sharpe - benchmark) * np.sqrt(len(r) - 1) / denominator))


def alpha_vs(returns: pd.Series, benchmark: pd.Series) -> dict:
    """Annualised CAPM alpha and its t-statistic against a benchmark."""
    joined = pd.concat([returns, benchmark], axis=1).dropna()
    if len(joined) < 24:
        return {}
    y, x = joined.iloc[:, 0].to_numpy(), joined.iloc[:, 1].to_numpy()
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    covariance = np.linalg.inv(design.T @ design) * (resid @ resid) / (len(y) - 2)
    return {"alpha_annual": float(coef[0] * 12), "beta": float(coef[1]),
            "alpha_t": float(coef[0] / np.sqrt(covariance[0, 0]))}


def simulate_investor(returns_ils: pd.DataFrame, *, active: dict[str, bool], months: int = 60,
                      deposit: float = 1000.0, paths: int = 100_000, block: int = 12,
                      fx_fee: float = 0.0025, tax: float = 0.25, seed: int = 7) -> dict:
    """Block bootstrap of a monthly depositor, the same market months for every strategy.

    returns_ils: monthly ILS returns net of trading costs, one column per strategy
    over a common period. A conversion fee is paid on each deposit and on the
    final sale. Active strategies pay tax each year on that year's gain (losses
    carried forward); buy-and-hold pays once at the end.
    """
    data = returns_ils.dropna()
    rng = np.random.default_rng(seed)
    n = len(data)
    blocks = int(np.ceil(months / block))
    starts = rng.integers(0, n, size=(paths, blocks))
    index = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(paths, -1)[:, :months]
    results = {}
    for name in data.columns:
        series = data[name].to_numpy(float)[index]
        value = np.zeros(paths)
        year_start = np.zeros(paths)
        carry = np.zeros(paths)
        paid_in = 0
        for m in range(months):
            value = (value + deposit * (1 - fx_fee)) * (1 + series[:, m])
            paid_in += 1
            if active.get(name) and (m % 12 == 11 or m == months - 1):
                gain = value - year_start - deposit * paid_in
                taxable = np.maximum(gain - carry, 0.0)
                carry = np.maximum(carry - gain, 0.0)
                value = value - tax * taxable
                year_start, paid_in = value.copy(), 0
        final = value * (1 - fx_fee)
        if not active.get(name):
            final = final - tax * np.maximum(final - deposit * months, 0.0)
        invested = deposit * months
        results[name] = {
            "p10": float(np.percentile(final, 10)), "p50": float(np.percentile(final, 50)),
            "p90": float(np.percentile(final, 90)), "p_loss": float((final < invested).mean()),
            **{f"p_reach_{t}": float((final >= t).mean()) for t in TARGETS_ILS},
        }
    return {"months": months, "deposit": deposit, "paths": paths, "sample_months": n,
            "from": str(data.index[0])[:7], "to": str(data.index[-1])[:7], "strategies": results}
