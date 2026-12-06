# Research engine additions — 2026-12-07 (Israel local date)

Implemented market context and frozen-forecast cost sensitivity in the weekly
research cycle, with no execution authority. Recorded a current context snapshot
at 2026-12-06T22:46:50Z; the latest complete bar was 2026-12-04. Existing 100
forward forecasts were preserved, not backfilled or replaced. Their outcomes have
not matured; current forward sensitivity has zero resolved observations.

## Fixed historical feature screen

1,624 observations from the trusted local selected-universe cache through
2026-10-29. Features use only prior daily bars. No parameter search was run.

| Feature / forward target | 2017–2024 mean rank correlation | 2025+ mean rank correlation |
| --- | ---: | ---: |
| Downside volatility / 21-session drawdown | 0.4754 (96 date cohorts) | 0.3371 (20 date cohorts) |
| Residual momentum / 21-session excess return | 0.0399 (96 date cohorts) | -0.1004 (20 date cohorts) |

This supports studying downside risk context, not a calibrated risk forecast or
profitable allocation. Residual momentum did not establish a directional edge.
Universe selection, adjusted-price revisions and overlapping outcomes remain
limitations. No context feature enters the trained production or research-model
input schema yet; future model ablations need separate untouched evidence.

## Cost sensitivity on earlier frozen forecasts

45 exploratory model/threshold/cost cells were reported, without selecting a winner.
For p >= 0.5, mean per-date excess return after 20bps round-trip assumption was
+0.279% for baseline, +0.407% for linear, +0.727% for trees. At 100bps these became
-0.521%, -0.393%, -0.073%. These are arithmetic selected-outcome diagnostics, NOT
compounded portfolio returns or new holdout strategy results. They expose cost
fragility; they do not authorize any threshold or strategy change.

## Initial current shortlist context

100/100 symbols had valid history. 94% were above MA200. This is the selected
shortlist, not full-market breadth. In a hypothetical equal-weight basket, mean
pair correlation was 0.281 and covariance raised variance 26.90 times relative
to the same assets under a zero-correlation assumption. Historical 95% daily tail
loss was 1.117%, based on only seven tail observations from 126 daily returns.
These metrics do not describe actual account holdings or a worst-case loss bound.

## Research priorities

1. Collect broker quote/fill timestamps and verified spread/depth to replace fixed
   cost assumptions with measured implementation shortfall. Requires confirming
   existing data feed access; no paid subscription or live-money test was started.
2. Point-in-time earnings/filing event risk using publication availability, rather
   than fiscal period dates. Current fundamentals cannot be backdated safely.
3. Grouped chronological feature ablation after sufficient forward context matures.
   Correlated features must not be treated as independent discoveries.

Sources:
- https://www.nber.org/papers/w20721
- https://docs.alpaca.markets/us/docs/paper-trading
- https://docs.alpaca.markets/us/docs/historical-stock-data-1
- https://www.sec.gov/search-filings/edgar-application-programming-interfaces
- https://scikit-learn.org/stable/auto_examples/inspection/plot_permutation_importance_multicollinear.html

Validation: 526 full Python tests, five final focused tests, and 37 workspace
checks passed locally. GitHub CI result is recorded separately in deployment evidence.
Paper outcomes and financial benefit remain unverified. All new reports carry
qualified=false and execution_authority=false.
