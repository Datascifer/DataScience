# SQL shortcuts — executable SQLite templates

A lightweight collection of 13 named queries for tabular analysis using
Python's standard-library SQLite and pandas. They run against an in-memory
database derived from the configurable synthetic regression generator; no
database account, server, credentials or external data are needed.

```bash
python -m sql.run_shortcuts
python -m sql.run_shortcuts --seed 123 --n 500 --min-target 1 --min-rows 5 --group-id 2
```

Results are individual CSVs in `outputs/sql_shortcuts/` (ignored by Git).
The driver creates tables and an index in memory, turns on query-only mode,
and binds parameters safely using SQLite named placeholders. It neither
writes to a production database nor executes user-supplied SQL. Open
[shortcuts.sql](shortcuts.sql) for the exact reusable queries.

| Shortcut | Purpose |
|---|---|
| SELECT / WHERE / ORDER BY / LIMIT | Filter, sort, sample top rows |
| GROUP BY / HAVING | Aggregate and filter groups |
| COUNT / NULLIF | Missing-value audits, safe denominator |
| CASE / COALESCE | Categories and simple illustrative null fallback |
| INNER JOIN | Match dimension keys |
| LEFT JOIN | Preserve unmatched dimension rows |
| WITH (CTE) | Chain derived calculations |
| ROW_NUMBER / DENSE_RANK | Rank within group |
| LAG / AVG OVER | Previous row and rolling row windows |
| SUM(CASE WHEN) | Conditional aggregation |
| EXISTS | Filter using matching records |
| UNION | Combine deduplicated results |
| CREATE INDEX / EXPLAIN QUERY PLAN | Inspect indexed access |

SQL data model: `observations` contains row_id, x1–x6, target, group_id and
is_outlier; `groups` has one row per group plus a deliberately unmatched
dimension row (to demonstrate LEFT JOIN). The label `segment` is synthetic.
The row windows are **not time series**: ordering by row_id is an illustration,
not an actual timestamp. Zero-fill via COALESCE is a syntax demonstration,
not a universal missing-data recommendation. Use fold-local preprocessing
when modeling. Indexes can accelerate queries but add storage and write costs;
EXPLAIN QUERY PLAN is a diagnostic, not a guaranteed performance measure.

Many queries transfer to DuckDB, PostgreSQL or Snowflake with minor syntax
changes. Their dialect-specific date functions, parameter placeholders,
QUALIFY and casts require review. Tested here using SQLite only.
