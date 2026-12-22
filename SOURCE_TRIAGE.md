# Source observations become review work

The weekly research cycle already fetches three registered research sources and
includes `source_watch` in its learning JSON and Markdown report. It now reconciles
every successful fetch into durable `source_triage.json` in that same memory
directory, persisted through the existing `ops-archive` workflow. This closes the
gap between a transient changed-hash notification and a reviewable research lead.

Hypothesis: durable deduplicated intake prevents source observations from being
lost or repeatedly investigated after rejection. The measurable acceptance is
idempotent intake, retained review decisions, recovery after interrupted writes
and one pending review per registered source. This is evidence engineering, not
an experiment or measured increase in trading returns.

Each item contains the registry URL, content digest, first committed observation
time, a static source-specific review question, `pending_review` and no experiment
plan. First observation includes initial baselining; it does not prove a change
since a known earlier version. Observation time is local evidence availability,
not publication time, which remains unknown. Page chrome and RSS churn can change
hashes without adding useful knowledge. No downloaded body text is saved, rendered
as instructions, executed or used to invent a market hypothesis.

The watcher passes freshly successful snapshots only; retained rows after a fetch
failure never freshen intake. It reconciles all successes, even unchanged hashes,
so a previously advanced watch snapshot cannot prevent recovery of missing queue
intake. Exact source/hash identities deduplicate across every status, including
rejection and supersession. A new hash supersedes an unread pending item with a
link to the new item; old items and terminal review reasons remain in history.
Pending work is bounded to one item per source; retained history is not pruned.

A fresh successful observation of a previously known digest withdraws any different
pending item for that source. The withdrawn item records the observed identity and
observation time; this evidence reference is separate from forward supersession
links. Prior review decisions remain unchanged and known digests are never reopened.
Stale reversion timestamps fail visibly. Failed fetches cannot withdraw work, and
repeated observations without a transition do not rewrite the queue. This prevents
an A-to-B-to-A source reversion from leaving B incorrectly actionable; it does not
establish the semantic value of either version or authorize an experiment.
New mutations must not predate the source's committed item/withdrawal observations;
human review timestamps do not set this watermark. Unchanged fetch times are not
all retained, so this is not a complete chronological observation ledger.

Review the actual source evidence before deciding whether it deserves more work.
The report exposes pending IDs, known URLs/questions and status counts. From a
serialized checkout of the archive memory, the offline reviewer interface is:

```powershell
python -m discovery.source_triage --memory <archive-research-directory>
python -m discovery.source_triage --memory <archive-research-directory> --id <pending-id> --decision rejected --reason "No relevant semantic change"
python -m discovery.source_triage --memory <archive-research-directory> --id <pending-id> --decision investigate --reason "Review availability-time handling before proposing a feature"
```

`investigate` means a research lead only. It grants no experiment, code, execution,
model staging or release authority. Before any later experiment, the team must
separately review and freeze a falsifiable hypothesis, source availability rules,
data/universe cutoff, fixed out-of-sample/Paper evaluation window, benchmark,
cost assumptions, acceptance/rejection thresholds and changed-evidence revisit
trigger. An unchanged rejected digest stays rejected regardless of fetch time.
This milestone supplies triage; the full hypothesis/evaluation queue remains future work.

The existing `ops-archive` concurrency group supplies a single research writer.
Local review must serialize with that writer and use an expected-head publication
lease; this module is not a multi-host queue or distributed lock. Atomic temporary
file replacement preserves the previous queue if writing fails; malformed state
fails visibly instead of resetting history. A future schema/registry change needs
explicit migration, not silent discard. The live Paper strategy and its existing
forward windows are unchanged.

The watch snapshot now also uses same-directory temporary-file replacement after
serialization, flush and file fsync. This replaces the previous direct truncating
write, whose partial-write failure mode was reproduced with an injected failure;
no production corruption incident is claimed. A failed watch replacement preserves
its previous bytes (or leaves no destination on a first write), cleans the temporary
file and fails visibly. Triage may already have advanced: these are two independently
replaced files, not a cross-file transaction. The next successful identical fetch
repairs the watch without duplicating triage IDs or losing review decisions.
This does not guarantee directory/power-loss durability or add multi-writer locks.
Malformed JSON or non-object root/row structures are rejected before any fetching
or triage mutation; existing malformed snapshots are never silently reset.
