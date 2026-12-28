# Time-series SQL dialects

Six matching analytics queries in each dialect: **DuckDB, PostgreSQL and
Snowflake**. Retain the earlier [13 SQLite shortcuts](../README.md). Queries
use a synthetic `observations(ts DATE, target DOUBLE PRECISION)` table.

| Query | DuckDB | PostgreSQL | Snowflake |
|---|---|---|---|
| Monthly aggregate | DATE_TRUNC | DATE_TRUNC | DATE_TRUNC |
| Rolling 7-row mean / previous reading | window OVER | window OVER | window OVER |
| Top three per month | QUALIFY | CTE then WHERE | QUALIFY |
| Seven-day date offset | INTERVAL | INTERVAL | DATEADD |
| Median by month | MEDIAN | PERCENTILE_CONT | PERCENTILE_CONT |
| Lagged seven-row change | LAG | LAG | LAG |

```bash
python -m pip install -r requirements-time-series.txt
python -m sql.dialects.run
```

The runner parses each query using SQLGlot in its declared source dialect,
checks it is a single read-only query, natively executes DuckDB in memory,
then translates PostgreSQL and Snowflake queries to DuckDB and verifies
ordered results agree with native DuckDB. These are eighteen query/dialect
checks. **Translation parity is not native PostgreSQL or Snowflake
execution.** The optional PostgreSQL service path exercises six native
PostgreSQL queries and verifies results against the DuckDB fixture.

```bash
# Set TEST_POSTGRES_DSN to an isolated disposable PostgreSQL instance.
python -m sql.dialects.run --postgres-from-env
```

Native tests create a connection-local temporary table and roll back the
transaction, never writing persistent schemas. The GitHub Actions workflow
provides a disposable PostgreSQL 16 container; no production credentials
are required. The local PostgreSQL initialization succeeded but the
environment blocked opening a Unix socket. Do not confuse SQLGlot
translation/parse success with native warehouse execution; Snowflake needs
a separate authorized account and test environment, not provided here.
No commercial service is contacted by this runner.

Results and check modes are saved to `outputs/sql_dialects/`. The fixture's
dates are unique and daily: SQL ROWS windows count rows, not elapsed days on
irregular data. QUALIFY filters window-function output; PostgreSQL uses a
CTE. See [Snowflake QUALIFY](https://docs.snowflake.com/en/sql-reference/constructs/qualify)
and [PostgreSQL window functions](https://www.postgresql.org/docs/current/tutorial-window.html).
Use these statements as syntax templates, not production data-access code.
