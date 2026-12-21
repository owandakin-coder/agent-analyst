"""Local coordination only. Agent execution is supplied by the scheduled Codex heartbeat."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from autonomy.coordinator import operate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["status","claim","renew","phase","finish","reconcile"])
    p.add_argument("--state",type=Path,required=True,help="Canonical original-project state path shared by every checkout")
    p.add_argument("--owner");p.add_argument("--task");p.add_argument("--evidence-key",default="unspecified")
    p.add_argument("--evidence-file",type=Path);p.add_argument("--phase");p.add_argument("--outcome")
    a=p.parse_args()
    e=json.loads(a.evidence_file.read_text(encoding="utf-8")) if a.evidence_file else None
    result=operate(a.state,a.action,owner=a.owner,task=a.task,evidence_key=a.evidence_key,
                   evidence=e,phase=a.phase,outcome=a.outcome)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":main()
