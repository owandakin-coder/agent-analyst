"""Features, risk filters, themes and ranking for US listed companies.

The ranking is a research shortlist, not a forecast: its predictive value is
unknown until discovery.memory has measured it on future prices.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

MAIN_EXCHANGES = {"Nasdaq", "NYSE", "NYSE American", "NYSE Arca", "CBOE"}
MIN_PRICE = 5.0
MIN_DOLLAR_VOLUME = 5_000_000.0
MIN_MARKET_CAP = 300_000_000.0
FINANCIAL_SIC = range(6000, 6800)
PINNED_VOLATILITY = 0.08      # an announced takeover freezes the price near the offer
GROWTH_MAX_CAP = 10e9         # small and mid caps
GROWTH_MIN_RATE = 0.20

# theme -> (industry codes, words searched in the company name and business description)
THEMES = {
    "ai": ((), r"artificial intelligence|machine learning|generative ai|large language model"),
    "data_centers": ((), r"data cent(?:er|re)|colocation|hyperscale|gpu cloud"),
    "semiconductors": ((3674, 3559, 3827), r"semiconductor|wafer|chiplet|foundry services"),
    "energy": ((1311, 1381, 1389, 2911, 4911, 4931, 4991, 1094, 3612, 3621),
               r"nuclear|uranium|solar|battery storage|power generation|electric grid"),
    "robotics": ((3569, 3535), r"robot|autonomous (?:systems|vehicle)|industrial automation|drone"),
    "quantum": ((), r"quantum comput|quantum technolog|quantum network"),
    "space": ((3760, 3761, 3764, 3769, 3663), r"satellite|spacecraft|launch vehicle|space (?:systems|infrastructure)"),
    "cyber": ((), r"cyber ?security|network security|endpoint security|identity security|zero trust"),
    "biotech": ((2834, 2835, 2836, 8731), r"biotechnolog|biopharma|therapeutics|gene therapy|genomic"),
}
# 3663 and 3569 are broad codes; they count only together with a word match.
WORD_REQUIRED = {3663, 3569}
CORE_TEXT = 300      # name, industry and the opening of the description: what the company is


def themes_for(sic: int, text: str) -> list[str]:
    if sic in FINANCIAL_SIC:      # a bank that lends to solar projects is a bank
        return []
    text = (text or "").lower()
    found = []
    for theme, (codes, words) in THEMES.items():
        # One passing mention far down a description is not the company's business.
        hits = [m.start() for m in re.finditer(words, text)] if words else []
        matched = bool(hits) and (len(hits) >= 2 or hits[0] < CORE_TEXT)
        by_code = sic in codes and sic not in WORD_REQUIRED
        if matched or by_code:
            found.append(theme)
    return found


def primary_listings(profiles: pd.DataFrame) -> pd.DataFrame:
    """One row per company on a main exchange; warrants, units and preferreds dropped."""
    rows = []
    for record in profiles.to_dict("records"):
        for ticker, exchange in zip(record["tickers"], record["exchanges"]):
            if exchange in MAIN_EXCHANGES and re.fullmatch(r"[A-Z]{1,4}(?:-[AB])?|[A-Z]{5}(?<![WURPQ])", ticker):
                rows.append({**record, "ticker": ticker, "exchange": exchange})
                break
    table = pd.DataFrame(rows)
    return table.drop_duplicates("ticker") if len(table) else table


def technicals(close: pd.Series, volume: pd.Series) -> dict:
    """Price features from at least about a year of daily data (empty when shorter)."""
    close = close.dropna()
    if len(close) < 210:
        return {}
    volume = volume.reindex(close.index).fillna(0.0)
    returns = close.pct_change().dropna()
    last = float(close.iloc[-1])

    def change(days: int, skip: int = 0) -> float:
        if len(close) <= days:
            return np.nan
        return float(close.iloc[-1 - skip] / close.iloc[-1 - days] - 1)

    year = close.iloc[-252:]
    dollar = (close * volume).iloc[-63:]
    sma200, sma50 = float(close.iloc[-200:].mean()), float(close.iloc[-50:].mean())
    return {
        "price": last, "dollar_volume": float(dollar.median()),
        "ret_1m": change(21), "ret_3m": change(63), "ret_6m": change(126), "ret_12_1": change(252, 21),
        "volatility": float(returns.iloc[-126:].std() * np.sqrt(252)),
        "max_drawdown_1y": float((1 - year / year.cummax()).max()),
        "from_high": float(last / year.max() - 1),
        "above_sma200": bool(last > sma200), "trend_up": bool(last > sma200 and sma50 > sma200),
        "extreme_days": int((returns.iloc[-126:].abs() > 0.30).sum()),
        "volume_spike": float(volume.iloc[-5:].mean() / (volume.iloc[-126:-5].median() + 1)),
        "history_days": int(len(close)),
    }


def _ratio(top: pd.Series, bottom: pd.Series) -> pd.Series:
    return (top / bottom.where(bottom.abs() > 0)).replace([np.inf, -np.inf], np.nan)


def fundamental_features(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    cap = t["price"] * t["shares"]
    t["market_cap"] = cap
    t["revenue_growth"] = _ratio(t["revenue"], t["revenue_prior"].where(t["revenue_prior"] > 1e6)) - 1
    t["quarter_growth"] = _ratio(t["quarter_revenue"],
                                 t["quarter_revenue_year_ago"].where(t["quarter_revenue_year_ago"] > 1e5)) - 1
    t["operating_margin"] = _ratio(t["operating_income"], t["revenue"])
    t["margin_change"] = t["operating_margin"] - _ratio(t["operating_income_prior"], t["revenue_prior"])
    t["return_on_assets"] = _ratio(t["net_income"], t["assets"])
    t["cash_flow_margin"] = _ratio(t["operating_cash_flow"], t["revenue"])
    t["price_to_sales"] = _ratio(cap, t["revenue"].where(t["revenue"] > 0))
    # Banks and insurers tag "revenue" inconsistently; ratios on it mislead.
    financial = t["sic"].isin(FINANCIAL_SIC)
    for name in ("revenue_growth", "quarter_growth", "operating_margin", "margin_change",
                 "cash_flow_margin", "price_to_sales"):
        t.loc[financial, name] = np.nan
    debt = t["long_term_debt"].fillna(0.0)
    t["debt_to_assets"] = _ratio(debt, t["assets"])
    t["dilution"] = _ratio(t["shares"], t["shares_year_ago"]) - 1
    burn = -t["operating_cash_flow"].where(t["operating_cash_flow"] < 0)
    t["cash_runway_years"] = _ratio(t["cash"], burn)
    # Altman Z'' (non-manufacturer form; not meaningful for banks and insurers).
    liabilities = t["liabilities"].fillna(t["assets"] - t["equity"])
    z = (6.56 * _ratio(t["current_assets"] - t["current_liabilities"], t["assets"])
         + 3.26 * _ratio(t["retained_earnings"], t["assets"])
         + 6.72 * _ratio(t["operating_income"], t["assets"])
         + 1.05 * _ratio(t["equity"], liabilities))
    t["altman_z"] = z.where(~t["sic"].isin(FINANCIAL_SIC))
    return t


def exclusion_reasons(row: dict) -> list[str]:
    """Why a company is too risky to rank (bankruptcy, manipulation, liquidity)."""
    def has(key: str) -> bool:
        value = row.get(key)
        return value is not None and not (isinstance(value, float) and np.isnan(value))

    reasons = []
    if not has("price") or row["price"] < MIN_PRICE:
        reasons.append("price_below_5")
    if not has("dollar_volume") or row["dollar_volume"] < MIN_DOLLAR_VOLUME:
        reasons.append("illiquid")
    if not has("market_cap") or row["market_cap"] < MIN_MARKET_CAP:
        reasons.append("small_or_unknown_market_cap")
    if not has("assets"):
        reasons.append("no_financial_statements")
    if row.get("bankruptcy_8k", 0):
        reasons.append("bankruptcy_filing")
    if row.get("delisting_notice_8k", 0):
        reasons.append("delisting_notice")
    if row.get("restatement_8k", 0):
        reasons.append("restatement")
    if row.get("late_filings", 0):
        reasons.append("late_filing")
    if has("equity") and row["equity"] < 0 and has("net_income") and row["net_income"] < 0:
        reasons.append("negative_equity_and_losses")
    if has("altman_z") and row["altman_z"] < 1.1 and has("net_income") and row["net_income"] < 0:
        reasons.append("distress_score")
    if has("cash_runway_years") and row["cash_runway_years"] < 1.0:
        reasons.append("cash_runway_under_1y")
    if has("dilution") and row["dilution"] > 0.20:
        reasons.append("dilution_over_20pct")
    if row.get("extreme_days", 0) >= 3:
        reasons.append("repeated_30pct_days")
    if has("ret_1m") and row["ret_1m"] > 1.0:
        reasons.append("price_doubled_in_a_month")
    if has("volatility") and row["volatility"] < PINNED_VOLATILITY:
        reasons.append("price_pinned_possible_takeover")
    return reasons


# score component -> {feature: sign}
COMPONENTS = {
    "momentum": {"ret_12_1": 1, "ret_6m": 1, "from_high": 1},
    "growth": {"revenue_growth": 1, "quarter_growth": 1, "margin_change": 1},
    "quality": {"return_on_assets": 1, "operating_margin": 1, "cash_flow_margin": 1},
    "value": {"price_to_sales": -1},
    "balance": {"debt_to_assets": -1, "dilution": -1},
}
WEIGHTS = {"momentum": 0.35, "growth": 0.25, "quality": 0.20, "value": 0.10, "balance": 0.10}


def rank(table: pd.DataFrame) -> pd.DataFrame:
    """Percentile scores among the companies that pass the filters.

    opportunity = the weighted upside score; reward_to_risk divides it by the
    company's own volatility and one-year drawdown percentile.
    """
    t = table.copy()
    if t.empty:
        return t
    for name, parts in COMPONENTS.items():
        ranks = pd.concat([(t[f] * sign).rank(pct=True) for f, sign in parts.items()], axis=1)
        t[f"score_{name}"] = ranks.mean(axis=1).fillna(0.5)  # unknown = middle, never a bonus
    t["opportunity"] = sum(t[f"score_{name}"] * weight for name, weight in WEIGHTS.items())
    risk = (t["volatility"].rank(pct=True) + t["max_drawdown_1y"].rank(pct=True)) / 2
    t["risk"] = risk.fillna(1.0)
    t["reward_to_risk"] = t["opportunity"] / (0.5 + t["risk"])
    t["rank"] = t["reward_to_risk"].rank(ascending=False, method="first").astype(int)
    return t.sort_values("rank")


def growth_candidates(ranked: pd.DataFrame) -> pd.DataFrame:
    """Small and mid caps that are actually growing, ordered by growth and momentum.

    A separate list because ranking by reward to risk favours quiet large names.
    These are the more volatile ones; the risk column travels with them.
    """
    if ranked.empty:
        return ranked
    fast = ranked[["revenue_growth", "quarter_growth"]].max(axis=1) >= GROWTH_MIN_RATE
    chosen = ranked[(ranked["market_cap"] < GROWTH_MAX_CAP) & fast].copy()
    chosen["growth_potential"] = 0.6 * chosen["score_growth"] + 0.4 * chosen["score_momentum"]
    chosen = chosen.sort_values("growth_potential", ascending=False)
    chosen["growth_rank"] = range(1, len(chosen) + 1)
    return chosen
