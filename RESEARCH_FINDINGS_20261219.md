# Paper progress and turnover research — 2026-12-19

Latest Paper mark: Dec18 20:46 UTC, $90,385.14. Relative to the first observed
$91,928.80 on Oct16: -$1,543.66 (-1.68%). Rolling-week marks available Dec14-Dec18:
+$1,366.18 (+1.53%). Since Dec15 close: +$2,559.55 (+2.91%). Changes may include
transfers/manual activity; cashflow-adjusted strategy profit remains unverified.

61 scoped confirmed broker orders yield 33 matched FIFO lots: gross -$1,257.09,
or -$1,342.85 with an ESTIMATED 10bps per side. Three unscoped orders and opening
cost basis for 80 sold shares remain excluded. Actual fees are unverified. Eight
quote references are measured, with 53 historical quotes missing. Their IEX or
unspecified BBO is not consolidated spread or a measured live execution cost.

The runtime and scoped evidence audit are healthy. Some management reads returned
transient HTTP544 errors; sequential retries recovered. No trading controls were
changed to work around data access.

## Fixed turnover hypothesis

At each weekly research rebalance, retain an existing low-volatility holding if
it remains trend-eligible and among the top eight. Fill the remaining slots from
best-ranked names, up to five. Compare against always selecting top five with
identical eligibility, caps, costs and 8% ex-ante volatility target. This is one
fixed rule, with no search over ranks/lookbacks. Missing holding history skips
the observation instead of inventing a cash exit.

Both arms use completed daily bars and start new forward ledgers. They never
submit broker orders, change stops/sizing or authorize a release. Existing
experiment windows are preserved. Any adoption needs separate forward validation.

## Chronological historical screen

Fifteen current-universe local snapshots through 2026-10-29, pinned by file/hash in
research_reports/turnover-buffer-20261219.json. Signals execute at the next session
open. Fractional holdings, estimated costs, a hard 50% exposure ceiling and zero
cash yield are simulated. This is not a full account, broker or live-voting replay.

| Window, 10bps per side | Buffered return | Reference return |
| --- | ---: | ---: |
| 2016-2019 | 37.58% | 31.70% |
| 2020-2021 | 15.72% | 17.96% |
| 2022-2024 | 14.68% | 10.59% |
| 2025-Oct2026 | 10.96% | 6.40% |

Full-screen nominal dollar turnover fell 50.87% at 10bps. This is not a count of
orders or actual broker savings. In 2025+, maximum drawdown was 10.85% vs 11.78%,
with similar mean exposure (46.40% vs 46.46%). At 20bps later-period returns were
10.37% vs 5.09%; at 50bps, 8.61% vs 1.25%. All cases, including zero, are retained.
The buffered arm underperformed in 2020-2021; it is not uniformly better.

Selection/survivorship bias, adjusted-price revisions and method-selection
hindsight remain. Later windows were retrospective data, not a newly untouched
holdout. No fitted parameter search was run, but an edge is not established.
Current Paper account changes must not be equated with these simulated returns.

## Actual forward progress

Older momentum/low-volatility pair: 10 paired marks, 9 completed daily return
intervals out of 20 required. Core trend/cash pair: three marks, two intervals.
The new buffer pair has zero forward observations and starts only on subsequent
scheduled open-market cycles. The existing paired XNYS gate now exposes progress
without changing qualification or release thresholds. Intraday counts do not
substitute for completed intervals. The learner has 300 immutable forecasts and
zero matured 21-session outcomes as of this review.

Validation: 547 full Python tests, 17 focused integration checks, four final
focused checks and 37 workspace tests passed locally. CI evidence is saved
separately. New research remains qualified=false/execution_authority=false.

Sources:
- https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs
- https://www.nber.org/system/files/working_papers/w18709/w18709.pdf
- https://www.aqr.com/-/media/AQR/Documents/Insights/Working-Papers/AQR--Craftsmanship-Alpha.pdf
