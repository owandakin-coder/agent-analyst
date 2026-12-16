"""Fixed core hypothesis at next-session opens, with explicit one-way cost stress."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from discovery.core_regime import allocations
from research_lab import advance_portfolio


def summarize(rows):
    table=pd.DataFrame(rows)
    windows={}
    for label,start,end in (("1994-2002","1994","2002-12-31"),("2003-2009","2003","2009-12-31"),
                            ("2010-2018","2010","2018-12-31"),("2019-2024","2019","2024-12-31"),
                            ("2025+","2025","2099")):
        part=table[(table["date"]>=start)&(table["date"]<=end)]
        windows[label]={}
        for name,g in part.groupby("strategy"):
            eq=g["equity"].to_numpy()
            if len(eq)<2:continue
            r=eq[1:]/eq[:-1]-1
            windows[label][name]={"sessions":len(g),"from":g["date"].iloc[0],"to":g["date"].iloc[-1],
                "return_pct":float((eq[-1]/eq[0]-1)*100),
                "max_drawdown_pct":float(np.max(1-eq/np.maximum.accumulate(eq))*100),
                "annualized_vol_pct":float(r.std(ddof=1)*np.sqrt(252)*100),
                "mean_exposure_pct":float(g["exposure"].mean()*100),
                "estimated_costs_usd":float(g["costs"].iloc[-1]-g["costs"].iloc[0])}
    return windows


def compare(frame: pd.DataFrame, cost_bps=10) -> dict:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Need ordered unique historical dates")
    values = frame[["open", "close"]].to_numpy(float)
    if len(frame) < 253 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Need at least 253 complete positive price rows")
    states, rows = {}, []
    for i in range(200, len(frame)):
        day = frame.index[i]
        asof = day.strftime("%Y-%m-%dT12:00:00+00:00")
        prices = {"SPY": float(frame["open"].iloc[i])}
        targets = allocations({"SPY": frame.iloc[max(0,i-201):i]}, prices, asof)
        week = list(day.isocalendar()[:2])
        for name, weights in targets.items():
            prior = states.get(name)
            if prior and prior["week"] == week:
                nav = prior["cash"] + sum(q*prices[t] for t,q in prior["quantities"].items())
                weights = {t:q*prices[t]/nav for t,q in prior["quantities"].items()}
            state, sample = advance_portfolio(prior, weights, prices, asof, cost_bps=cost_bps)
            state["week"] = week
            states[name] = state
            rows.append({"date": str(day.date()), "strategy": name, **{k:sample[k] for k in ("equity","costs","exposure")}})
    return {"windows": summarize(rows), "rows": rows, "cost_bps_one_way": cost_bps,
            "qualified": False, "execution_authority": False,
            "limitations": ["Fixed rule, no parameter optimization; later windows are retrospective, not new untouched data.",
                             "SPY adjusted opens, fractional simulated holdings, zero cash yield and estimated costs.",
                             "Weekly rebalancing with a hard 50% exposure cap can trim drift above the cap.",
                             "No actual broker execution, complete live voting replay or completed forward qualification."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices",type=Path,required=True,help="Dated CSV with open and close")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    frame=pd.read_csv(args.prices,index_col=0,parse_dates=True)
    result={"source_sha256":hashlib.sha256(args.prices.read_bytes()).hexdigest(),
            "source_from":str(frame.index[0].date()),"source_to":str(frame.index[-1].date()),
            "cost_stress":{str(c):{k:v for k,v in compare(frame,c).items() if k!="rows"} for c in (10,20,50)}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
