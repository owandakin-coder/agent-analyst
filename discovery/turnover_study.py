"""Fixed rank-buffer screen at next-session opens; no live release authority."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery.turnover_buffer import allocations
from discovery.improvement_study import summarize
from research_lab import advance_portfolio


def compare(data, cost_bps=10):
    common=sorted(set.intersection(*(set(f.index) for f in data.values())))
    if len(common)<253:raise ValueError("Need 253 aligned rows")
    frames={t:f.loc[common] for t,f in data.items()}
    for f in frames.values():
        if not isinstance(f.index,pd.DatetimeIndex) or f.index.has_duplicates or not f.index.is_monotonic_increasing:
            raise ValueError("Need unique ordered dates")
        x=f[["open","close"]].to_numpy(float)
        if not np.isfinite(x).all() or (x<=0).any():raise ValueError("Incomplete prices; no fills are invented")
    states,rows,active,last_week={},[],{},None
    for i in range(201,len(common)):
        day=pd.Timestamp(common[i]);stamp=day.strftime("%Y-%m-%dT12:00:00+00:00")
        prices={t:float(f["open"].iloc[i]) for t,f in frames.items()}
        past={t:f.iloc[max(0,i-201):i] for t,f in frames.items()}
        week=list(day.isocalendar()[:2])
        if week!=last_week:
            active=allocations(past,prices,stamp,states)
            last_week=week
        for name,target in active.items():
            prior=states.get(name)
            if prior and prior["week"]==week:
                nav=prior["cash"]+sum(q*prices[t] for t,q in prior["quantities"].items())
                target={t:q*prices[t]/nav for t,q in prior["quantities"].items()}
            updated,sample=advance_portfolio(prior,target,prices,stamp,cost_bps=cost_bps)
            before=(prior or {}).get("quantities",{})
            traded=sum(abs(updated["quantities"].get(t,0)-before.get(t,0))*prices[t]
                       for t in set(before)|set(updated["quantities"]))
            updated["week"]=week;states[name]=updated
            rows.append({"date":str(day.date()),"strategy":name,"turnover_notional":traded,
                         **{k:sample[k] for k in ("equity","costs","exposure")}})
    windows=summarize(rows)
    table=pd.DataFrame(rows)
    turnover={n:float(g["turnover_notional"].sum()) for n,g in table.groupby("strategy")}
    return {"windows":windows,"turnover_notional":turnover,"rows":rows,
            "cost_bps_one_way":cost_bps,"qualified":False,"execution_authority":False,
            "limitations":["Selected-current-universe and revised adjusted-price bias remain.",
                           "Fixed top5 entry/top8 retention is one hypothesis; no parameter search was run.",
                           "Chronological later windows are retrospective, not new untouched data.",
                           "No complete live-voting, stops, broker rejections or actual-account replay."]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args();data={};sources={}
    for file in sorted(a.cache.glob("*_*.pkl")):
        ticker=file.name.split("_")[0]
        if ticker.startswith("VIX"):continue
        f=pd.read_pickle(file) # trusted local DataManager cache only
        if {"open","close"}.issubset(f) and (ticker not in data or len(f)>len(data[ticker])):
            data[ticker]=f
            sources[ticker]={"file":file.name,"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),
                             "rows":len(f),"from":str(f.index[0].date()),"to":str(f.index[-1].date())}
    r={"symbols":sorted(data),"data_snapshots":sources,"source_latest":str(min(f.index[-1] for f in data.values()).date()),
       "cost_stress":{str(c):{k:v for k,v in compare(data,c).items() if k!="rows"} for c in (0,10,20,50)}}
    a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(r,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(r,indent=2))


if __name__=="__main__":main()
