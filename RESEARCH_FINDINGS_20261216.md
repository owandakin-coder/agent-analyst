# Profit and research review — 2026-12-16

Paper snapshot through 2026-12-15 20:45 UTC: equity $87,825.59, a change of
-$4,103.21 (-4.46%) from the first observed mark on 2026-10-16. Last seven calendar
days: -$2,523.31 (-2.79%). These are account-equity changes, not verified strategy
profit after transfers/manual activity. SPY endpoint prices changed -10.34% over
the full observed window, but this is not an exposure-matched total-return comparison.

60 scoped broker-confirmed orders yielded 26 matched FIFO lots, gross -$985.82.
An assumed 10bps per side makes this -$1,061.36; actual fees are unverified. Opening
cost basis for 80 sold shares is missing, and three unscoped orders stay excluded.
The short 0-2-day lots contributed -$522.33 gross, while 11d+ lots contributed
-$515.31 gross. This motivates continued churn/entry-quality and market-risk
research; it does not justify relaxing exits or changing risk limits.

The continuous learner has 200 immutable forward forecasts, latest issued Dec12,
and zero matured 21-session outcomes yet. Existing momentum/low-volatility research
has 176 intraday observations per strategy, but not enough paired completed sessions
for qualification. Counts are not independent evidence or profit proof.

## Changes delivered

1. Fixed execution-cost event-envelope parsing. Actual database verification now
   finds seven measured BBO snapshots, 53 missing historical snapshots and two
   latency observations. The report previously incorrectly marked all 60 quotes
   missing. Per-user/connection/account and original order/request joins remain strict.
2. Added a fixed core trend/cash research pair to the live shadow pipeline and the
   existing paired completed-session review. Existing models and live core policy
   are untouched. New observations start only on subsequent real scheduled cycles.
3. Added a reproducible chronological next-session-open historical stress screen,
   including multiple market regimes and 10/20/50bps one-way transaction costs.

## Fixed SPY core screen

Adjusted daily history: 1993-01-29 to 2026-12-14. Provider's missing Dec15 terminal
bar is recorded and excluded; interior gaps are never filled. Both simulations
have a hard 50% exposure cap, estimated costs and zero cash yield. This is a sleeve
comparison, not a full account or live-voting/broker replay.

| 2025+ / cost per side | Trend/cash return | Static return | Trend/cash max drawdown | Static max drawdown |
| --- | ---: | ---: | ---: | ---: |
| 10bps | 7.75% | 11.33% | 5.11% | 10.18% |
| 20bps | 7.44% | 11.26% | 5.21% | 10.19% |
| 50bps | 6.52% | 11.07% | 5.50% | 10.21% |

In 2003-2009 at 10bps, trend/cash returned 26.03% vs static 24.45%, with drawdown
9.58% vs 31.82%. Benefits vary by regime. The recent-period return sacrifice means
this has NOT demonstrated a general return improvement. It remains a risk-control
hypothesis for forward measurement. Historical later windows were not newly
untouched data; the rule was fixed without tuning, but hindsight risk remains.

## Next evidence required

Compare the new pair using 20 completed paired XNYS return intervals, with unchanged
production identity and scoped durable checkpoints. Preserve existing experiment
windows. Continue collecting timestamped news/fundamentals and broker cost evidence.
Do not widen stops, increase leverage or promote a model based on this screen.
No real-money deployment is authorized or performed.

Sources:
- https://mebfaber.com/2017/12/13/episode-86-quantitative-approach-tactical-asset-allocation/
- https://www.aqr.com/insights/research/journal-article/a-century-of-evidence-on-trend-following-investing
- https://www.federalreserve.gov/econres/feds/when-do-low-frequency-measures-really-measure-transaction-costs.htm

Validation: full Python tests passed (543); final focused tests and workspace checks
passed. Deployment/CI evidence is saved separately. All new research stays unqualified.
