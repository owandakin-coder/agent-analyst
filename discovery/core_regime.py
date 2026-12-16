"""A fixed core trend/cash hypothesis; research only, never a broker order."""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

VARIANTS = ("core_trend_cash_v1", "core_static_spy_v1")


def allocations(data: dict, prices: dict, asof: str) -> dict:
    frame = data.get("SPY")
    if frame is None or "close" not in frame or "SPY" not in prices:
        return {}
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Core research needs unique ordered dated bars")
    now = datetime.fromisoformat(asof.replace("Z", "+00:00"))
    if now.tzinfo is None:
        raise ValueError("Core research requires aware time")
    cutoff = now.astimezone(ZoneInfo("America/New_York")).date()
    past = frame[[d.date() < cutoff for d in frame.index]]["close"].iloc[-200:]
    if len(past) != 200 or not np.isfinite(past).all() or (past <= 0).any():
        return {}
    if (cutoff - past.index[-1].date()).days > 7:
        return {}
    # Fixed before forward collection: no search over lookbacks or entry thresholds.
    return {VARIANTS[0]: {"SPY": .5} if past.iloc[-1] > past.mean() else {},
            VARIANTS[1]: {"SPY": .5}}
