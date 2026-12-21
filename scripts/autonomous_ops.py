"""Deploy and inspect the autonomous runtime without printing credentials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROJECT = "sofowpweliticltlbxrj"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["status", "performance", "review-orders", "review-execution-costs", "review-experiments", "audit-research", "verify-audit", "verify-daily-risk", "verify-scanner", "deploy-db", "deploy-api", "verify-scheduler", "verify-research", "restart-worker", "train-candidate"])
    args = parser.parse_args()
    if args.action in {"restart-worker", "train-candidate"}:
        restart_worker("retrain.yml" if args.action == "train-candidate" else "execution_poll.yml")
        return
    config = dotenv_values(ROOT / ".env")
    token = os.environ.get("SUPABASE_ACCESS_TOKEN") or config.get("SUPABASE_ACCESS_TOKEN")
    if not token:
        raise SystemExit("SUPABASE_ACCESS_TOKEN is required")

    def query(sql):
        request = urllib.request.Request(
            f"https://api.supabase.com/v1/projects/{PROJECT}/database/query",
            data=json.dumps({"query": sql}).encode(),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            method="POST",
        )
        from scripts.read_query import read_query
        return read_query(request, args.action)

    if args.action == "deploy-db":
        sql = "\n".join(path.read_text(encoding="utf-8") for path in sorted((ROOT / "supabase/migrations").glob("*.sql")) if path.name >= "20261015")
        query("begin;\n" + sql + "\ncommit;")
        print("Autonomous scheduler migration applied")
    elif args.action == "deploy-api":
        env = dict(os.environ, SUPABASE_ACCESS_TOKEN=token)
        subprocess.run(["npx.cmd" if os.name == "nt" else "npx", "--yes", "supabase", "functions", "deploy", "api", "--project-ref", PROJECT, "--no-verify-jwt", "--use-api"], env=env, cwd=ROOT, check=True)
    elif args.action == "status":
        print(json.dumps(query("select public.autonomous_runtime_status() as runtime"), indent=2))
    elif args.action == "review-experiments":
        import sys
        sys.path.insert(0, str(ROOT))
        from discovery.improvement import forward_comparison
        rows = query("select user_id,broker_account_id,execution_request_id,strategy,observed_at,equity,payload "
                     "from public.research_observations where strategy in "
                     "('trend_momentum_v1','trend_lowvol_v1','spy_risk_budget_v1','core_trend_cash_v1','core_static_spy_v1',"
                     "'lowvol_buffered_v1','lowvol_reference_v2') order by observed_at")
        print(json.dumps(forward_comparison(rows), indent=2, allow_nan=False))
    elif args.action == "review-execution-costs":
        import sys
        sys.path.insert(0, str(ROOT))
        from discovery.execution_costs import report
        rows = query((ROOT / "scripts/execution_costs.sql").read_text(encoding="utf-8"))
        print(json.dumps(report(rows), indent=2, allow_nan=False))
    elif args.action == "review-orders":
        import sys
        sys.path.insert(0, str(ROOT))
        from discovery.improvement import scoped_order_report
        rows = query("select user_id,broker_connection_id,broker_account_id,broker_order_id,"
                     "symbol,side,status,quantity,requested_price,created_at,"
                     "coalesce(payload->>'filled_qty',payload#>>'{payload,filled_qty}') as filled_qty,"
                     "coalesce(payload->>'filled_avg_price',payload#>>'{payload,filled_avg_price}') as filled_avg_price "
                     "from public.broker_orders order by created_at")
        print(json.dumps(scoped_order_report(rows), indent=2, allow_nan=False))
    elif args.action == "performance":
        import sys
        sys.path.insert(0, str(ROOT))
        from account_performance import summarize_marks
        marks = query("select user_id,broker_account_id,observed_at,equity,"
                      "payload->>'cash' as cash,payload->>'benchmark_price' as benchmark_price,"
                      "payload->>'strategy_config_hash' as strategy_config_hash,"
                      "payload->>'model_id' as model_id,payload->>'signal_source' as signal_source "
                      "from public.paper_account_marks where payload->>'source'='paper_broker_snapshot' "
                      "order by observed_at")
        print(json.dumps(summarize_marks(marks), indent=2))
    elif args.action == "audit-research":
        result = query((ROOT / "scripts/research_audit.sql").read_text(encoding="utf-8"))
        print(json.dumps(result, indent=2))
        audit = result[0]["research_audit"]
        if any(audit[name] for name in ("missing_account_marks", "missing_risk_checkpoints", "missing_independent_research", "scope_violations")):
            raise SystemExit(1)
    elif args.action == "verify-scheduler":
        # Roll back every change, including control state and test requests.
        sql = (ROOT / "tests/autonomous_scheduler.sql").read_text(encoding="utf-8")
        print(query(sql))
    elif args.action == "verify-research":
        print(query((ROOT / "tests/research_state.sql").read_text(encoding="utf-8")))
    elif args.action == "verify-daily-risk":
        print(query((ROOT / "tests/daily_risk_atomic.sql").read_text(encoding="utf-8")))
    elif args.action == "verify-scanner":
        print(query((ROOT / "tests/market_scanner.sql").read_text(encoding="utf-8")))
    elif args.action == "verify-audit":
        audit_sql = (ROOT / "scripts/research_audit.sql").read_text(encoding="utf-8")
        audit_sql = audit_sql.replace("where created_at >=", "where id=(select request_id from audit_fixture_scope) and created_at >=")
        fixture = (ROOT / "tests/research_audit.sql").read_text(encoding="utf-8")
        print(query(fixture.replace("-- AUDIT QUERY", audit_sql)))


def restart_worker(workflow: str = "execution_poll.yml") -> None:
    """Restart a broken chain, without duplicating an active or queued run."""
    api = f"https://api.github.com/repos/owandakin-coder/agent-analyst/actions/workflows/{workflow}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "ATZMA-operations"}
    with urllib.request.urlopen(urllib.request.Request(api + "/runs?per_page=10", headers=headers), timeout=20) as response:
        runs = json.load(response)["workflow_runs"]
    if any(run["status"] in {"queued", "in_progress", "waiting", "requested", "pending"} for run in runs):
        print(f"{workflow} already active; no dispatch needed")
        return
    github_token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not github_token:
        result = subprocess.run(["git", "credential", "fill"], input="protocol=https\nhost=github.com\n\n", text=True, capture_output=True,
                                env=dict(os.environ, GCM_INTERACTIVE="Never"), cwd=ROOT, check=True)
        credential = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        github_token = credential.get("password")
    if not github_token:
        raise SystemExit("No GitHub credential available for recovery")
    headers["Authorization"] = "Bearer " + github_token
    headers["Content-Type"] = "application/json"
    request = urllib.request.Request(api + "/dispatches", data=b'{"ref":"main"}', headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=20) as response:
        print(f"{workflow} dispatched:", response.status)


if __name__ == "__main__":
    main()
