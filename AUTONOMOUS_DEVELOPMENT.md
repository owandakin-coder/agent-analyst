# Durable autonomous improvement

The existing local ATZMA heartbeat is the activation mechanism. It monitors every
15 minutes and attempts one bounded project improvement when due every four hours.
It runs until the owner disables it. This is recurring agent activation, not a
claim that chat subagents remain resident indefinitely. It requires the configured
Codex computer/app, network, connected tools and available model allowance.
The independent GitHub Paper runtime remains separately scheduled.

## Team and first cycle

The coordinator owns implementation/publication. Two separate agents research and
criticize independently, exchange findings, and review the final change. Today the
two advisors cross-reviewed the plan and selected bounded read-only diagnostic
retries as the first repair, grounded in actual transient HTTP544 evidence.
They found and required corrections to claim resumption, canonical cross-checkout
state, independent review binding and HTTP response cleanup before approval.

The retry allowlist is status, performance, review-orders, review-execution-costs,
review-experiments and audit-research. All verify-* fixtures, deployment, restart,
training and unknown actions remain single-attempt. Reads have at most three
attempts, bounded socket timeouts/backoff and a 55-second retry-start budget.
This is not a hard total cancellation guarantee for a streaming response.
Authentication/validation, malformed JSON and unknown failures are not retried.

## One durable local state

Every checkout invokes scripts/autonomy_cycle.py with the SAME explicit --state
path. For this installation it is:
`C:\Users\Ea Arage\Downloads\agent analyst\.qa_tools\autonomy-runtime\state.json`.

The state records active owner/task/evidence key, lease, phase, checkpoint,
last_attempt, last_success, next_due and complete terminal/reconciliation history.
An OS file lock serializes state updates, and an atomic replacement preserves
the previous state if serialization fails. Locks are released by the OS on process
exit. These are single-host coordination guarantees, not distributed locking or
proof that a model/agent process is alive. Do not share this file across hosts.

Commands are status, claim, renew, phase, finish and reconcile. Use a fresh run
owner for each claim and a stable task/evidence key. A one-hour lease blocks new
claims. Renew it during useful work. Expiry yields reconcile_required; it never
grants permission for a second writer. Prove no active writer, inspect remote
commits/CI/deployment, retain evidence and reconcile before resuming the same item.
Unknown ownership or unavailable evidence means leave the item blocked, not steal it.

Persist pending review/CI/deploy details with phase --evidence-file. This lets a
later run resume the exact pending state. No new task while an old task is active.
Completed/rejected/blocked task/evidence pairs cannot repeat without changed
relevant evidence. Reconciled unfinished work can resume. Failed work never updates
last_success. A terminal run sets next_due four hours later.

Completion validates two distinct review agents bound to an exact diff hash, a
commit identity, passing tests, successful CI for that commit, publication and
head-lease verification. These are supplied audit attestations from trusted agents,
not cryptographic proof or independent verification of external facts. The agent
must actually inspect the tools/results and must not manufacture attestations.

## Work selection and publication

Read autonomy/backlog.json, the private run history and current evidence. Prioritize
real failures, evidence integrity, correctness, validated user value, then features.
Choose one falsifiable benefit and a relevant acceptance test. Use primary sources
for research; record availability dates and distinguish simulations from fills.
Do not repeatedly rerun rejected experiments or change a forward protocol mid-window.

Use fresh main in an isolated checkout; preserve the dirty user root. Never replace
unknown concurrent edits. Review the final exact diff, run appropriate tests, then
publish with expected-head compare-and-swap. If main moves, inspect and re-review
before retrying. Uncertain publication is reconciled against the remote, not blindly
repeated. Keep pending CI as pending and finish only after its actual success.
Rollback must be narrow and preserve unrelated changes; never reset trading stops.

## Roadmap

First: reliable diagnostics, scoped data completeness and durable team continuity.
Next: broker activity/cashflow evidence so account changes can be separated from
flows and manual trading; missing information stays unverified. Then connect source
changes to a structured research/hypothesis queue with rejection/revisit criteria.
Longer-term: expand point-in-time features and comparisons only after existing
forward windows mature. Engineering tests and more agents are not profitability
proof. Production trading/model changes remain subject to the existing runbook.
