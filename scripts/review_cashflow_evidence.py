"""Inspect a private activity export offline; no broker or database access."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cashflow_evidence import review_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Private JSON with expected_scope, window_start/end and evidence")
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        report = review_evidence(data.get("evidence"), expected_scope=data["expected_scope"],
                                 window_start=data["window_start"], window_end=data["window_end"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        print(json.dumps({"status": "invalid_input", "error": "Cannot validate private input; check contract."}))
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["contract_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
