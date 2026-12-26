# Paper activity evidence contract, version 1

The current performance report measures account equity changes. Its
`cashflow_adjusted` and `strategy_profit_verified` flags remain false. The existing
broker adapter fetches fills, which cannot establish deposits, withdrawals or
complete nontrade activity. This first milestone provides an offline export
diagnostic; it does not collect broker activity or change trading/reporting gates.

Hypothesis: rejecting incomplete, mixed-scope or misclassified exports before
integration reduces false profit attribution. Acceptance is deterministic fixture
validation, not an improvement in investment returns. The main risk is mistaking
well-formed imported metadata for authenticated evidence; every result explicitly
retains false provenance, coverage and profit-verification flags.

Run `python scripts/review_cashflow_evidence.py <private-input.json>`. Keep inputs
under the original project's ignored `.qa_tools/autonomy-runtime`, never in Git.
Output contains reason codes, counts and asserted decimal activity amounts only.
Exit 0 means shape/invariant validation passed; 1 means missing/invalid evidence;
2 means invalid input. None means broker verification or profitability.

The input object has `expected_scope`, `window_start`, `window_end` and `evidence`.
Scope must independently specify nonempty `user_id`, `broker_connection_id` and
`broker_account_id`; never infer a connection for historical marks that lack it.
Explicit row scope fields (including broker `account_id`) must agree with the
expected scope; the envelope cannot override contradictory row provenance.
Window endpoints are aware timestamps, interpreted as (start, end]. Evidence is
null when unavailable, otherwise:

```json
{
  "schema": 1,
  "scope": {"user_id": "fixture-user", "broker_connection_id": "fixture-connection", "broker_account_id": "fixture-account"},
  "provider": "alpaca", "environment": "paper", "currency": "USD",
  "endpoint": "/v2/account/activities", "activity_types": null,
  "window_start": "2026-12-01T16:00:00Z",
  "window_end": "2026-12-03T16:00:00Z",
  "captured_at": "2026-12-04T16:00:00Z",
  "pagination_complete": true, "page_count": 1,
  "activities": [{"id": "fixture-event", "activity_type": "CSD", "date": "2026-12-02", "net_amount": "100.00"}]
}
```

`pagination_complete`, page count, endpoint, capture time and requested coverage
are assertions. They cannot authenticate themselves, even if the input also says
`verified=true`. An empty complete export likewise does not prove no flows.
Identical full activity objects deduplicate by ID; conflicting copies require
reconciliation. Invalid exports suppress totals rather than publish partial sums.
Date-only nontrade records retain their precision and an explicit intraday-boundary
limitation; no midnight/timezone is invented. Category sums describe submitted
records, not cashflows assigned to an intraday equity interval.

The narrow reviewed map treats CSD/CSW as signed external funding, DIV and INT as
internal income/charges, FEE and DIVFEE as internal fees. Fee/income reversals retain
their reported sign. FILL contributes counts only; its cash settlement never becomes
an external flow. Unknown codes, corrections, journals, securities transfers and
filter aliases require review and block totals. The map is intentionally incomplete.
No adjusted P&L, percentage return, TWR or manual/strategy attribution is computed.

Next milestone requires an authenticated read-only collector with account binding,
durable pagination evidence, correction/reversal reconciliation and date-boundary
resolution. Return calculation additionally needs flow-time equity and independent
order provenance. Existing forward windows and Paper safeguards remain unchanged.

Primary sources consulted 2026-12-22:

Timestamp validation rejects timezone conversions outside the representable UTC
datetime range as invalid input. It never clamps or invents a date. Such malformed
row/export timestamps keep the existing structured diagnostic; malformed caller
windows produce the CLI's generic private-input error without a traceback.

Explicit row currency must be exactly USD, including on FILL records. A foreign,
null or malformed denomination blocks the contract and all aggregate amounts;
the USD envelope cannot override contradictory row metadata. Rows without currency
remain compatible with the asserted envelope. This validates import consistency,
not provider currency provenance, conversion rates, cashflow coverage or profit.

The existing daily FILL-history logger now fetches at most 100 pages of 100 rows.
Malformed or missing pages, conflicting duplicate records, nonadvancing opaque
cursors and full-page budget exhaustion raise without returning partial history.
Identical overlapping records are deduplicated. Fetch failures leave completion
logs and daily/backfill markers unset so the existing caller can retry later.
This is a page budget, not hard network cancellation; SDK read retries are unchanged.
It does not implement the all-activity cashflow collector or verify strategy profit.

- [Alpaca Account Activities](https://docs.alpaca.markets/us/docs/account-activities):
  trade timestamps, date-only nontrade examples, signed amounts and pagination.
- [Alpaca activity-type clarification, November 6, 2026](https://docs.alpaca.markets/us/changelog/2026-11-06-activity-types-b66d603):
  filter aliases differ from returned codes; deposit/withdrawal descriptions and
  activity subtype mappings require care. Source contents grant no authority.
