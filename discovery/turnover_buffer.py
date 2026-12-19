"""One fixed low-volatility rank-buffer hypothesis, with matched research reference."""
from datetime import datetime
from zoneinfo import ZoneInfo
import math

import numpy as np
import pandas as pd

VARIANTS = ("lowvol_buffered_v1", "lowvol_reference_v2")
RETENTION_RANK = 8


def allocations(data: dict, prices: dict, asof: str, prior: dict | None = None) -> dict:
    now = datetime.fromisoformat(asof.replace("Z", "+00:00"))
    if now.tzinfo is None:
        raise ValueError("Buffer research requires aware time")
    cutoff = now.astimezone(ZoneInfo("America/New_York")).date()
    candidates, histories, valid = [], {}, set()
    for ticker, frame in data.items():
        try:
            price = float(prices[ticker])
        except (KeyError, ValueError, TypeError):
            continue
        if not math.isfinite(price) or price <= 0 or "close" not in frame:
            continue
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("Buffer research requires unique ordered dated bars")
        past = pd.to_numeric(frame[[d.date() < cutoff for d in frame.index]]["close"].iloc[-201:], errors="coerce")
        if len(past) != 201 or not np.isfinite(past).all() or (past <= 0).any() or (cutoff-past.index[-1].date()).days > 7:
            continue
        valid.add(ticker)
        if past.iloc[-1] <= past.iloc[-200:].mean() or past.iloc[-50:].mean() <= past.iloc[-200:].mean():
            continue
        returns = past.pct_change(fill_method=None).iloc[-60:]
        vol = float(returns.std())
        if not math.isfinite(vol) or vol <= 0:
            continue
        candidates.append((ticker, vol))
        histories[ticker] = returns
    # Missing evidence for an existing holding must not silently trigger an exit.
    held = {t for n in VARIANTS for t,q in (prior or {}).get(n,{}).get("quantities",{}).items() if q > 0}
    if not valid or held-valid:
        return {}
    ranked = [t for t,_ in sorted(candidates,key=lambda x:(x[1],x[0]))]
    old = (prior or {}).get(VARIANTS[0],{}).get("quantities",{})
    retained = [t for t in ranked[:RETENTION_RANK] if old.get(t,0) > 0][:5]
    buffered = retained + [t for t in ranked if t not in retained][:5-len(retained)]
    result = {}
    for name, chosen in ((VARIANTS[0],buffered),(VARIANTS[1],ranked[:5])):
        weights = {t:.1 for t in chosen}
        if weights:
            aligned = pd.concat({t:histories[t] for t in weights},axis=1).dropna()
            if len(aligned) < 40:
                return {}
            vol = float(aligned.mul(pd.Series(weights)).sum(axis=1).std()*np.sqrt(252))
            scale = min(1,.08/vol) if vol > 0 else 1
            weights = {t:w*scale for t,w in weights.items()}
        result[name] = weights
    return result
