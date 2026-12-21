# ATZMA evidence and release contract

## Autonomous engineering team (owner instruction 2026-12-21)

Follow AGENTS.md and AUTONOMOUS_DEVELOPMENT.md for recurring project improvement.
The existing ATZMA local heartbeat is the sole development activation mechanism:
15-minute monitoring and one bounded improvement when due every four hours. The
configured app/computer and tools must be available; chat agents are not perpetual
processes. Existing GitHub runtime scheduling is independent.

Use two independent consulting reviewers and one implementation coordinator, a
single explicit original-project state path and fresh run owner, atomic local
state, renewable lease and evidence-based crash reconciliation. Never steal an
expired claim. Preserve existing research windows and the dirty user checkout.
Record exact final diff, independent approvals, tests, commit, head lease and CI
before marking a task complete. A resumed development automation is never
permission to resume a Paper pause, reset a risk stop or enable real-money trading.

The first small repair adds bounded retries only for the explicit read diagnostics
in scripts/read_query.py. Verify-* SQL fixtures and every mutation remain excluded.
The local private ledger records actual outcomes; autonomy/backlog.json records
priorities, not claims that any task is already complete or a financial edge exists.

## Turnover-buffer hypothesis and session progress (2026-12-19)

`discovery.turnover_buffer` registers lowvol_buffered_v1 and lowvol_reference_v2.
Both use completed daily history, the same MA200/MA50 eligibility, 60-session
volatility, 8% ex-ante volatility target, five target positions, 10% target/name,
50% exposure ceiling, estimated costs and weekly rebalancing. The buffered arm
retains eligible existing holdings within the top eight ranks, then fills from
the best names. The reference always picks top five. One fixed rule is tested;
there is no rank/lookback optimization or change to production exits/stops.

The reference has a new ledger because both arms exclude today's daily bar.
Never splice the older trend_lowvol_v1 window into this pair. Missing/stale
holding history skips new observations rather than inventing an exit. Existing
scope/lease/checkpoint rules apply, without additional market-data requests.
Quantities are held between weekly rebalances subject to the shared hard cap.
New first observations credit no historical return and have no execution authority.

Reproduce with `python -m discovery.turnover_study --cache <trusted-cache> --out <json>`.
The fifteen selected-current-universe snapshots through 2026-10-29 are pinned by
file/hash in research_reports/turnover-buffer-20261219.json. Prior-history signals
execute at the next open, with all 0/10/20/50bps one-way scenarios reported. These
are retrospective screens with selection/survivorship/revision bias, not a new
untouched holdout or complete broker/live-voting replay. No qualification follows.
At 10bps, nominal dollar turnover fell 50.87%. In 2025+, return was 10.96% vs 6.40%
and drawdown 10.85% vs 11.78%. In 2020-2021 it lagged (15.72% vs 17.96%). These
mixed results merit bounded forward research, not automatic adoption.

The paired XNYS gate now reports observation_progress below its qualification
threshold: paired marks, completed intervals, remaining intervals and first/last
sessions. Existing validation supplies the counters; same user/account/request,
model, source, cost assumptions and regular-session checks remain mandatory.
Qualification/promotion thresholds are unchanged. At Dec19 the older pair had
9/20 completed intervals, core regime 2/20, and the new pair zero. Existing windows
remain intact and only natural scheduled cycles can begin the new forward window.

Research basis: https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs
and https://www.nber.org/system/files/working_papers/w18709/w18709.pdf
These motivate studying turnover/cost trade-offs, not profit claims for this system.

## Broker execution-cost evidence (2026-12-08)

`python scripts/autonomous_ops.py review-execution-costs` reads one latest
cumulative broker receipt per order. Its static SQL joins the original
submit_requested event by order, user AND execution request. Later duplicate
attempts never replace that reference. It separates user/connection/account scopes
and emits scope hashes instead of account identifiers. Partial cumulative fills
are measured once, not summed across receipts; conflicting snapshots fail visibly.

The broker now retains bid, ask and their own exchange timestamp alongside the
existing trade/decision price timestamp. Submission references are persisted
through the existing durable prepare/update hooks, without another market-data
request or any change to submission, verification, pause, risk or sizing rules.
Snapshots explicitly leave the feed unspecified; never label them SIP/NBBO or
executable depth without separate entitlement/provenance evidence.

The report measures side-correct decision-to-fill price shortfall weighted by
filled reference notional. Positive means worse (higher buy/lower sell price).
This includes movement between decision and fill, not just spreads/fees, and a
negative shortfall is NOT trading profit. Historical orders without quotes still
have decision-price diagnostics; no historical spread is fabricated. Valid quote
comparisons require positive uncrossed bid/ask, an aware timestamp no later than
capture and at most 120 seconds old, matching decision price, and capture no later
than original broker submission. Stale/mismatched quotes are reported separately.
Reference-to-fill latency starts at the broker submission-reference capture,
not the beginning of model inference. Missing fill timestamps stay missing.

Initial read-only audit: 53 confirmed scoped orders, three legacy unscoped orders
excluded, zero measured quote spreads. Actual commissions/fees remain unverified.
Paper fills do not establish live impact, queue effects or real execution costs.
Keep existing conservative cost scenarios until sufficient comparable fresh
evidence matures; this report has no execution, release or qualification authority.
Historical and forward validation still require the paired completed-session gate.

## Owner-authorized Paper policy and research panel

The owner explicitly approved Entry as advisory in this chat on 2026-11-05.
`live.approval_rule: trend_defense` requires Trend and Defense agreement; broker
verification, pauses, risk stops, sizing and model release gates still apply.
This approval supersedes the earlier instruction to preserve Entry's veto.

`research_agents.count` enables up to 10,000 quantitative parameter variants
(3,000 configured). Set it to 0 to disable. Momentum, moving-average distance
and mean-reversion variants share 200 valid positive close observations and run
as vectorized calculations, without LLM calls, subprocesses or broker access.
`decision_ready.research_agents` retains per-ticker family counts and failures
to obtain valid history. It grants no execution or model-release authority.
These correlated variants are not 3,000 independently trained models, independent
research observations, completed forward sessions or evidence of profitability.
The historical model/RiskManager gate does not replay this research panel.

The deployment runs Paper execution. Shadow portfolios and broker results have
different provenance and are never treated as interchangeable returns.

## Bounded improvement experiments (2026-12-05)

`trend_momentum_v1` and `trend_lowvol_v1` add research-only shadow portfolios:
200/50-session trend eligibility, 126-session momentum or 60-session low-volatility
ranking, up to five 10% name budgets, 50% total exposure ceiling and an 8% annual
ex-ante volatility target. `spy_risk_budget_v1` is the same-risk-budget reference.
Targets refresh weekly; intervening ticks mark held quantities. Volatility is
an estimate, not a guaranteed realized-risk bound. All retain the existing 10 bps
shadow turnover assumption. They never influence orders, model votes or releases.
Their forward window begins at their first actual sample, without backfilling.
`python scripts/autonomous_ops.py review-experiments` reuses XNYS completed-session,
same-account/request/time/model/schema/cost pairing against the risk-budget SPY
reference. At least 21 daily marks are needed. Even a passed research comparison
has `qualified=false` and no execution/release authority.
The existing daily governance artifact includes this research comparison, without
feeding it into model promotion/rollback decisions or sending additional alerts.

`python scripts/autonomous_ops.py review-orders` separates user/connection/account
scopes and matches only explicit confirmed broker fills. It excludes unscoped
legacy rows, discloses missing evidence/opening lots, and reports cost sensitivity
at 0/10/20 bps. Matched-lot profit is not whole-account or whole-strategy profit.

`python -m discovery.improvement_study --prices <trusted-cache> --orders <scoped-json> --out <directory>`
screens the fixed variants at next-session opens after prior-close signals, on
common dates, with weekly rebalancing and cost stress at 10/20/30 bps. Today's
selected universe is survivorship-biased. Fractional simulated fills, no intraday
stops and no full broker/voting replay make this a historical shadow screen, not
a completed model gate. Reports remain `qualified=false`; a favorable screen
cannot authorize more risk, bypass a pause, or qualify a challenger model.

## Evidence captured each open-market cycle

- The broker's observed equity/cash and SPY quote, scoped to the broker connection.
- Content hash of the active weights and normalization files; hash of actual
  observation values rather than just their shape.
- Model actions, risk-scaled actions, regime, veto reasons and decision summary.
- Independent momentum, mean-reversion and defensive allocations, plus champion,
  cash and 50%-SPY/50%-cash shadow portfolios.
- When staged: candidate predictions through the same veto/risk controls; after
  release: previous-model shadow predictions for rollback comparisons.
- Broker-confirmed filled quantities/prices, including partial fills. Accepted
  orders do not count as fills. Fill-versus-decision-price basis points are
  weighted by reference notional with buy/sell signs applied correctly.

Shadow portfolios mark existing holdings before choosing the next allocation.
They use a 50% exposure ceiling and 10 bps per turnover (5 bps fee allowance plus
5 bps slippage assumption). This is an estimate, not a broker fee measurement.
Missing holding prices abort the calculation. Missing SPY prices produce no SPY
observation. Actual fees remain unverified, and raw account equity is explicitly
not a cashflow-adjusted or strategy-only return: transfers/manual activity can
change it. No advantage claim can be made from the initial empty ledger.

## Durable risk state

State is keyed by user, broker connection and strategy. It preserves account and
risk peaks, entry prices, trailing highs, Kelly outcomes and shadow holdings.
Every write requires an active owned Paper lease and matching state version.
State and research observations are committed in one database transaction before
broker submission. Duplicate checkpoint writes do not duplicate observations.
The worker persists state on aborted/partial cycles as well. A missing state
backend, unavailable broker positions or unavailable duplicate check blocks new
execution. Account snapshots are not silently replaced by stale cached balances.

## Candidate lifecycle

1. Monthly training uses rolling, non-overlapping training/validation/test
   periods ending before the current New York date. Runtime config is unchanged.
2. The existing backtest gate still screens return/Sharpe/drawdown and rejects
   missing or non-finite metrics. It stages a candidate only; the production
   snapshot is restored even if the gate crashes.
   This historical screen simulates the model and RiskManager; it does not replay
   unanimous live votes, broker sizing/verification or fills. Stage reports label
   this scope explicitly. Never present these returns as measured Paper execution.
3. A pending candidate's forward window is preserved for at least 45 calendar
   days across retrains, unless its comparison base has been superseded.
4. Daily governance uses paired observations from the same user and execution
   request, with matching champion hash, schema and cost assumptions. It keeps
   the last paired mark per completed New York day. Today is excluded.
   Schema 2 observations must fall inside an XNYS regular trading session;
   weekends, holidays and observations after an early close do not count.
   Paired strategies require the same timestamp and account/request scope.
   Evidence predating this candidate's staging or this release is excluded.
5. At least 21 daily marks (20 completed return intervals) are required per
   eligible account. Repeating intraday samples or adding accounts cannot
   substitute for elapsed sessions. Candidate and champion are normalized to
   the first paired mark, not compared from different inception dates.
6. Median candidate return must beat the champion by 0.5 percentage points,
   meet the SPY shadow return, have drawdown no more than 1 percentage point worse,
   and Sharpe at least the champion's and at least zero. These are empirical
   release rules, not a statistical guarantee of future profitability.
7. On release, exact prior artifacts and a content-addressed release report
   are retained in `models/rollback`. Only committed releases reach workers.
8. After at least 5 completed paired return intervals, the previous model can
   trigger rollback if it beats the active model by 2 percentage points while
   clearing the same drawdown/Sharpe constraints. Hash mismatches stop releases.

The monthly retrain and daily release workflows share a concurrency group.
Git history retains older releases. A single new candidate cannot replace a
champion solely because a historical backtest looked good.

## Verification

```powershell
python -m pytest -q
npx --yes deno test supabase/functions/api/*_test.ts
npx --yes deno check supabase/functions/api/index.ts
python scripts/autonomous_ops.py verify-scheduler
python scripts/autonomous_ops.py verify-research
python scripts/autonomous_ops.py verify-daily-risk
python scripts/autonomous_ops.py verify-audit
python scripts/autonomous_ops.py audit-research
python scripts/autonomous_ops.py performance
```

The SQL integration checks create isolated fixtures inside a rolled-back
transaction, never decrypt broker credentials, and never submit orders. The
browser fixture verifies populated/empty/signed-out views without using a real
account. Research API reads require authentication; private tables/RPCs are not
accessible to anonymous or authenticated database roles directly.

`performance` reads actual Paper account marks and keeps each user/account
separate. It reports raw equity changes and sampled drawdown, including the
actual observation timestamps. Transfers/manual activity and unverified fees
prevent treating this as verified strategy profit. Its SPY endpoint price
comparison is not dividend-adjusted or matched for exposure. No annualized
profit claim or model-release authority follows from this report.
Decision events and cycle results record `signal_source` so trend-driven cycles
can be distinguished from model proposals. Older records lack this field.

New account marks, decision events and cycle results record `strategy_config_hash`
for the trading/risk/cost/universe settings and effective core/pause/loss-limit
overrides. `performance` separates contiguous config/model/signal epochs, including
returns to an earlier configuration. Legacy marks remain unverified; no historical
identity is invented. Epoch returns still include cashflows/manual activity and
do not authorize model release or prove profitability.

Deploy database changes before the Edge API, then publish the worker/UI commit.
The GitHub watchdog and the additional chat monitor check execution freshness.
Forward validation requires real elapsed market sessions and cannot be replaced
by unit tests, a synthetic fixture, or an empty successful poll.

Daily risk observations use an atomic user/day upsert. The original baseline,
breach timestamp and reset-required latch survive subsequent normal observations;
only the separate authorized reset flow can clear an existing stop. Unreadable
broker secrets terminate an owned lease with a safe reverification error rather
than repeatedly expiring it. Never replay failed requests or clear dead letters
to make health green. `recent_dead_letters` includes historical failures for 24h.
Duplicate-order attempts append evidence without changing the original broker
fill. Existing ledger references must match user, connection and broker account.
Unreadable connections require a complete replacement Paper key pair and fresh
verification; the monitor must not copy credentials between accounts.

Each monitoring pass should also run `audit-research`. It inspects the last
24 hours (from the research deployment on 2026-10-16) and exits nonzero for a
successful Paper cycle missing account marks, scoped durable state or the five
core shadow strategies, or for cross-account evidence. Zero scheduled cycles
means forward execution remains unverified. `verify-audit` proves detection of
missing, complete and incorrectly scoped evidence in a rolled-back transaction.

Broker acceptance is never a fill. Execution state uses explicit finite
`filled_qty` and `filled_avg_price`; partial or ambiguous receipts stop the
batch until reconciliation. Existing open broker orders block new submissions.
Exchange quote timestamps, control state and market openness are checked again
before each submission. Download timestamps cannot make old quotes fresh.
Whole-share orders must fit the calculated budget. Shadow allocations target
post-cost equity so the 50% exposure ceiling holds after costs (schema 2).

## Daily market discovery (research only)

`Daily Market Research Scanner` runs at 22:30 UTC Monday-Friday, after the
regular US close in either daylight-saving season. It can also be dispatched
without placing any orders. `/worker/scanner/*` requires the existing worker
token; `/me/market-scan` requires authentication and returns only the current
verified Paper connection's results. Tables have no direct member/anonymous access.
`python scripts/autonomous_ops.py verify-scanner` tests claims and permissions
inside a rolled-back transaction.

The scanner reads Alpaca's active tradable US equities on supported listed
exchanges (including ETFs), in batches of 200. It tries SIP, falling back to IEX
only on HTTP 403. The actual feed, coverage and exclusion counts are retained.
IEX dollar volume is venue-only, not consolidated market liquidity. Screening
requires price >= $5, feed dollar volume >= $1m and finite recent ordered daily
bars. Rank = log10(feed dollar volume) + min(abs(daily change percent),10)/10.
The top 30 are attention candidates, not buy signals; negative movers count too.
History depth, corporate-action effects and sector diversification are not yet
validated. They must be addressed before training a model on this dynamic universe.

No scanner output modifies `config.yaml`, model artifacts, risk state, broker
verification, pauses or execution requests. Same-day claims are idempotent,
active scans are leased, failed attempts can retry after 30 minutes. A new scan
clears the previous report; failed/empty/missing/stale states are explicit.
Connection/account/credential changes invalidate stored and in-flight results.
Scanner success is never forward execution or model performance evidence.
Monitor the additional workflow for actual failures; do not rerun just to create
market evidence during closures. No credentials should appear in job logs.

## Member comparison scorecard

Live observation normalization uses the same float32 population standard deviation
as TradingEnvironment. Regression tests compare every observation value at the
same window and portfolio state; matching array dimensions alone is insufficient.

### Trend-history correction (2026-10-23)

The original live lookback counted calendar days, then discarded feature warm-up
rows. It supplied fewer than 200 processed sessions. The trend voter silently
substituted the spot close for MA200. Across the first 127 decision cycles all
1,905 trend votes had MA200 equal to price; 762 buy proposals produced no approved
buys. Those cash-only results cannot establish strategy quality.

Live fetches now request at least two calendar years and require 200 processed
rows per ticker after the primary/broker fallback. The trend voter independently
returns an explicit HOLD for insufficient, non-finite or non-positive history.
No trend average is fabricated from a spot price. Existing thresholds, risk
stops and broker verification still apply; a corrected input does not guarantee
an approved trade or positive returns. Record this correction as a break in
strategy behavior when interpreting historical evidence. A newly staged candidate
must still accumulate its own completed paired sessions after staging.

The Research screen compares six shadow portfolios on a shared daily window.
Only complete same-request/same-timestamp groups with one champion hash, schema 2
and 10 bps costs are used. Account and model boundaries cannot be pooled. Today,
weekends and observations outside normal regular hours are omitted. The last
common observation per earlier date is normalized to the first common daily mark.
These observations are not necessarily official closing marks. The scorecard is
informational: holiday/early-close calendars, candidate staging boundaries and
all release decisions remain the responsibility of `model_registry.py`.

The API paginates up to 6,000 observations with an as-of cutoff and stable ordering,
filters the current verified Paper connection, and labels a capped history.
The UI discards responses after user, connection, credential-version or session
changes. Downloads contain comparison statistics, not credentials or account IDs.
Cash-only model behavior is explicitly disclosed; zero return is not a quality claim.

For an offline review of a single scoped JSON export:

```powershell
node scripts/evidence_report.cjs scoped-observations.json results/strategy-quality.md
```

Keep raw account exports in an ignored local directory. The report does not train,
stage, promote, resume or execute anything. Never use its 20-interval progress
counter as a replacement for the candidate's own paired completed-session gate.


## Continuous learner v1 (2026-12-06)

`discovery.learning` is a research-only prequential learner connected to the existing
scheduled weekly research cycle. It never places orders, stages a model, changes
production weights, resumes a pause or changes risk controls. Passing a historical
screen does not replace the paired completed-session Paper release gate or owner
approval for real-money deployment.

The separate `research/learning_v1.jsonl` journal stores immutable forecasts,
features, rationale, source hashes, code hash, training digest and delayed outcomes.
Same-day ticker forecasts are idempotent. Hash chaining detects corruption, not
malicious rewriting/authenticity. The existing archive workflow is the single writer.
Never merge historical study journals into this forward journal.

Current technical/SEC financial scores and publication-filtered headlines are fused
with SPY trend/volatility. Missing observations stay missing. Legacy undated scans
may only be imported as observations NOW within seven days, never backdated.
Fundamental scores are observed snapshots, not reconstructed historical filings.
Headlines require timezone-aware publication times and a seven-day freshness window.
Lexical tone is a heuristic; optional TF-IDF text predictions require matured,
timestamped text observations. This weekly learner is not a real-time market feed;
the existing live runtime continues to own real-time inputs and broker verification.

Labels measure stock excess return versus SPY after an ESTIMATED 20bps round-trip
cost over 21 daily-price intervals, starting at the first close after issuance.
Only completed daily bars are used; missing/nonpositive prices censor the outcome.
No forward fill, invented delisting return or unconfirmed trade becomes a label.
Price-row intervals here are not independent exchange-calendar certification.
Training requires 120 matured rows across 12 distinct issuance dates, a seven-day
calendar embargo, a rolling three-year window, and train-only preprocessing.
Correlated symbols do not count as additional date cohorts.

Fixed families: empirical baseline, regularized linear/logistic models, shallow
histogram boosted trees, and conditional text models. Expected return and close-mark
drawdown are research estimates. Adaptive research weights use earlier OOS Brier
errors, retain a baseline share and shrink toward baseline under a drift warning.
Sigmoid probability calibration and empirical 80% residual intervals use only
previously issued OOS forecasts. They are absent when evidence is insufficient;
interval coverage is not guaranteed. Overlapping cohorts are not independent and
the drift heuristic is not a formal significance test. No hyperparameter search
or automatic production optimization occurs.

Weekly reports include Brier, log loss, MAE, calibration bins, missing outcomes and
drift status. Existing trade/missed-opportunity diagnostics remain descriptive:
legacy archive fills may include manual/unscoped activity and are NOT supervised
strategy labels. Use `autonomous_ops.py review-orders` for scoped confirmed-fill
FIFO diagnostics; incomplete opening cost bases remain explicitly excluded.

`discovery.source_watch` checks bounded official SEC/sklearn/arXiv resources,
records change hashes and access failures, and treats source contents as untrusted.
It is a research change watch, not an autonomous literature reviewer; it cannot
execute downloaded content or adopt a new strategy. New sources/methods still need
review and forward validation.

Reproduce the historical technical-only screen with:
`python -m discovery.learning_study --cache <trusted-local-cache> --out <isolated-output>`.
The 2026-12-06 screen produced 1,442 OOS predictions in 103 date cohorts through
2026-10-29. Brier: baseline 0.25144, linear 0.25709, trees 0.25591 (lower is better).
No consistent ML advantage was demonstrated. The selected current universe and
revised adjusted prices carry survivorship/revision bias. This is not a portfolio
backtest, full live-voting replay or completed Paper validation. Forward collection
must mature before any qualification claim; all new reports remain qualified=false.


## Market context and economic sensitivity (2026-12-07)

The weekly research cycle writes `market_context_<date>.json` and
`forecast_diagnostics_<date>.json` into ops-archive/research. Context snapshots are
also immutable journal events; new forecasts retain `research_context` explicitly
marked model_input=false. Existing trained feature schema and execution inputs are
unchanged. Do not backfill new context into earlier forward forecasts.

`discovery.market_context` uses only bars dated before the current New York day.
It requires 201 complete positive price rows per symbol, excludes missing values
without filling, and rejects duplicate/unordered price dates. A newest bar older
than seven calendar days marks the whole report stale; this freshness check is not
an exchange-calendar completion certificate. Volumes need 126 valid positive rows.
Missing volume leaves liquidity metrics unknown rather than inventing liquidity.

Features: MA200 breadth of the observed shortlist; 63-session downside volatility;
20/126-session volatility ratio; 126-session beta; 63-session residual momentum;
median 20-session adjusted dollar-volume proxy and relative volume. Dollar volume
is not a current bid/ask spread, executable depth or verified market impact.
An equal-weight research basket reports correlation, correlation-driven variance
multiplier and historical daily tail loss, with the number of tail observations.
It is not the actual account portfolio, leverage instruction or a risk-stop reset.

`discovery.forecast_diagnostics` joins frozen forecasts to outcomes known by asof.
Missing/invalid outcomes are censored, future outcomes excluded, duplicate outcomes
rejected. Fixed probability thresholds 0.5/0.6/0.7 are displayed across 0/10/20/50/100
round-trip cost bps. Arithmetic excess return is equally weighted by issuance date,
not compounded as a portfolio return. Report all tested cells; never select a
winning threshold on this report and call the same observations a new holdout.
The 120-row/12-date descriptive minimum does not certify independent evidence.
No cell can authorize trading, staging, production changes or qualification.

Reproduce fixed-formula feature screening using trusted local snapshots only:
`python -m discovery.context_study --cache <trusted-cache> --out <isolated-json>`.
The first screen contained 1,624 symbol observations: mean cross-sectional rank
correlation of historical downside volatility with future 21-session close-mark
drawdown was 0.4754 over 96 date cohorts (2017-2024), and 0.3371 over 20 date cohorts
(2025+ through 2026-10-29). Residual momentum versus future excess return was 0.0399
and -0.1004 respectively. These fixed formulas use past bars, no tuned parameters;
they are retrospective feature screens with selected-universe/revision bias,
not independent returns, calibrated risk forecasts or completed Paper validation.
Forward context observations must mature before use in a new model comparison.

Research basis and next candidates:
- Trading-cost robustness: https://www.nber.org/papers/w20721
- Paper execution limitations: https://docs.alpaca.markets/us/docs/paper-trading
- Quotes/depth provenance before an execution-cost model:
  https://docs.alpaca.markets/us/docs/historical-stock-data-1
- Point-in-time filing/event features need publication timestamps, not fiscal
  period dates: https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- Grouped feature ablation must use untouched chronological data; correlated
  features can hide individual importance:
  https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html

Next priorities are broker quote/fill cost attribution and point-in-time earnings/
filing event risk, once the necessary timestamped sources and entitlement are
verified. No paid data subscription, new broker access or automatic literature-to-
strategy execution is introduced by these research modules.


## Profit review and core regime hypothesis (2026-12-16)

The Paper review uses separate account scopes and broker snapshots. Latest equity
2026-12-15: $87,825.59 vs first observed $91,928.80 (2026-10-16), -$4,103.21/-4.46%.
The latest seven-calendar-day window changed -2.79%. This is not cashflow-adjusted
strategy profit. Confirmed FIFO diagnostics cover 26 matched lots, gross -$985.82;
three unscoped legacy orders and 80 sold shares without known opening cost basis
remain excluded. No opening cost basis is invented.

Execution-cost report correction: durable submit_requested events wrap the broker
payload. The SQL now returns the original immutable event and the parser supports
both direct and nested references without crossing user/order/request scope. The
actual database review recovers seven measured quote spreads, with 53 older orders
still missing quotes, instead of falsely reporting all 60 as missing. A regression
covers both event envelopes. Observed IEX/unspecified-feed BBO is not NBBO, executable
depth or a fee estimate; the small sample cannot replace conservative cost stress.

`discovery.core_regime` adds two research-only weekly shadow ledgers, both capped
at 50% exposure with the existing estimated costs and atomic scoped checkpoints:
- core_trend_cash_v1: SPY when its last COMPLETE daily close is above its fixed
  200-session mean; otherwise cash. No search over lookbacks or thresholds.
- core_static_spy_v1: matched 50%-SPY reference under the same accounting/costs.

Only dated, ordered, positive, complete history is accepted. Today's/future daily
bars are excluded; missing/stale history produces no new observation. New ledgers
start at their first real cycle, with initial costs and zero historical return
credit. Existing experiment windows, production models, core allocation, tactical
sizing, stops and pauses remain intact. These ledgers do not replay the actual
owner's core rebalancing band or the rest of the account portfolio.

`review-experiments` and daily governance include the new paired comparison using
the existing completed XNYS-session gate. The report remains research-only and
cannot stage, promote or authorize execution. A core comparison needs its own
forward window; historical prices or previous experiments cannot fill it.

Reproduce the fixed historical screen:
`python -m discovery.core_regime_study --prices <dated-open-close.csv> --out <isolated-json>`.
Use the same assumptions: prior close signal, following session open execution,
weekly rebalance, 50% exposure ceiling, zero cash yield, fractional simulation,
and one-way costs of 10/20/50bps. The fixed chronology includes 1994-2002,
2003-2009, 2010-2018, 2019-2024 and 2025+. Later periods are retrospective screens,
not a new untouched holdout; there is no fitted model/parameter optimization.

The downloaded SPY adjusted history spans 1993-01-29 through 2026-12-14. The provider
returned an all-missing final bar for 2026-12-15; it was explicitly truncated and
recorded in provenance. No interior gap was filled or removed. Historical screens
exclude that missing date and cannot be called current broker performance.
In 2025+ at 10bps/side, trend/cash returned 7.75% vs matched static 11.33%, with
max drawdown 5.11% vs 10.18%. Lower drawdown came with lower return; no profitability
upgrade is claimed. Paper evidence is required before any policy adoption.

Research references:
https://mebfaber.com/2017/12/13/episode-86-quantitative-approach-tactical-asset-allocation/
https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing
These describe broader historical hypotheses, not proof of this system's edge.
