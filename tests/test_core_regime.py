import numpy as np
import pandas as pd
import pytest

from discovery.core_regime import allocations,VARIANTS
from discovery.core_regime_study import compare
from research_lab import evaluate_shadows


def frame():
    index=pd.bdate_range("2025-01-01",periods=280)
    return pd.DataFrame({"close":np.linspace(100,140,280),"open":np.linspace(100,140,280)},index=index)


def test_only_completed_history_controls_core_and_missing_data_is_not_a_cash_forecast():
    f=frame();now=f.index[-2].strftime("%Y-%m-%dT15:00:00Z")
    a=allocations({"SPY":f},{"SPY":140},now)
    f.iloc[-2:]=1
    assert allocations({"SPY":f},{"SPY":140},now)==a
    assert a[VARIANTS[0]]==a[VARIANTS[1]]=={"SPY":.5}
    down=frame().iloc[::-1].set_axis(frame().index)
    assert allocations({"SPY":down},{"SPY":140},now)[VARIANTS[0]]=={}
    bad=frame();bad.iloc[-5]=np.nan
    assert allocations({"SPY":bad},{"SPY":140},now)=={}
    assert allocations({"SPY":frame()},{"SPY":140},"2026-12-16T12:00:00Z")=={}


def test_core_shadow_has_no_first_tick_profit_and_preserves_the_week():
    f=frame();day=f.index[-1]+pd.Timedelta(days=1)
    now=day.strftime("%Y-%m-%dT15:00:00Z")
    s,obs=evaluate_shadows({}, {"SPY":f},{"SPY":140},{},timestamp=now)
    for n in VARIANTS:
        r=next(x for x in obs if x["strategy"]==n)
        assert r["return"]<=0 and r["release_authority"] is False
        assert r["volatility_target"] is None
    # Another cycle in the same ISO week cannot select a new target from changed history.
    later=(day+pd.Timedelta(minutes=15)).strftime("%Y-%m-%dT15:15:00Z")
    t,_=evaluate_shadows(s,{"SPY":f},{"SPY":140},{},timestamp=later)
    assert t[VARIANTS[0]]["quantities"]==pytest.approx(s[VARIANTS[0]]["quantities"])


def test_execution_day_close_cannot_change_historical_orders_and_costs_are_charged():
    f=frame()
    a=compare(f,10);changed=f.copy();changed.iloc[-1,changed.columns.get_loc("close")]=1
    assert compare(changed,10)["rows"]==a["rows"]
    free=compare(f,0)
    for n in VARIANTS:
        paid=[r for r in a["rows"] if r["strategy"]==n]
        zero=[r for r in free["rows"] if r["strategy"]==n]
        assert paid[-1]["equity"] < zero[-1]["equity"]
        assert all(r["exposure"]<=.50000001 for r in paid)
