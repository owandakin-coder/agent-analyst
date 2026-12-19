import numpy as np
import pandas as pd
import pytest

from discovery.turnover_buffer import allocations,VARIANTS
from discovery.turnover_study import compare


def histories():
    i=np.arange(270);days=pd.bdate_range("2025-01-01",periods=len(i))
    return {f"T{n}":pd.DataFrame({"open":100*np.exp(i*.001+np.sin(i)*(.001+n*.0001)),
                                "close":100*np.exp(i*.001+np.sin(i)*(.001+n*.0001))},index=days) for n in range(9)}


def test_buffer_retains_eligible_rank6_but_exits_rank9_or_failed_trend():
    data=histories();prices={t:float(f.close.iloc[-1]) for t,f in data.items()}
    stamp=(data['T0'].index[-1]+pd.Timedelta(days=1)).strftime('%Y-%m-%dT12:00:00Z')
    prior={VARIANTS[0]:{'quantities':{'T5':1}}}
    a=allocations(data,prices,stamp,prior)
    assert 'T5' in a[VARIANTS[0]] and 'T5' not in a[VARIANTS[1]]
    b=allocations(data,prices,stamp,{VARIANTS[0]:{'quantities':{'T8':1}}})
    assert 'T8' not in b[VARIANTS[0]]
    data['T5']['close']=data['T5']['close'].iloc[::-1].to_numpy()
    assert 'T5' not in allocations(data,prices,stamp,prior)[VARIANTS[0]]
    for w in a.values():assert len(w)<=5 and max(w.values())<=.1 and sum(w.values())<=.5


def test_missing_held_history_and_today_prices_do_not_create_signals():
    data=histories();prices={t:100 for t in data}
    day=data['T0'].index[-1];stamp=day.strftime('%Y-%m-%dT12:00:00Z')
    a=allocations(data,prices,stamp)
    for f in data.values():f.loc[day,'close']=1e8
    assert allocations(data,prices,stamp)==a
    data['T5'].iloc[-3,data['T5'].columns.get_loc('close')]=np.nan
    assert allocations(data,prices,stamp,{VARIANTS[0]:{'quantities':{'T5':1}}})=={}


def test_next_open_simulation_cannot_see_that_days_close_and_charges_costs():
    d=histories();paid=compare(d,10)
    for f in d.values():f.iloc[-1,f.columns.get_loc('close')]=1
    assert compare(d,10)['rows']==paid['rows']
    free=compare(histories(),0)
    for n in VARIANTS:
        p=[x for x in paid['rows'] if x['strategy']==n]
        z=[x for x in free['rows'] if x['strategy']==n]
        assert p[-1]['equity']<z[-1]['equity'] and p[-1]['costs']>0


def test_progress_does_not_lower_release_threshold():
    from datetime import datetime,timezone
    from model_registry import forward_gate
    rows=[]
    for i,day in enumerate(pd.bdate_range('2026-10-01',periods=4)):
        for strategy in ('candidate','champion'):
            rows.append(dict(user_id='u',broker_account_id='a',execution_request_id=str(i),strategy=strategy,
                equity=100,observed_at=f'{day:%Y-%m-%d}T16:00:00Z',
                payload=dict(champion_id='m',source='shadow_simulation',schema_version=2,cost_bps=10)))
    passed,r=forward_gate(rows,'candidate','m',require_benchmark=False,now=datetime(2026,12,19,tzinfo=timezone.utc))
    assert not passed and r['eligible_accounts']==0
    assert r['observation_progress'][0]['completed_return_intervals']==3
    assert r['observation_progress'][0]['remaining_intervals']==17
