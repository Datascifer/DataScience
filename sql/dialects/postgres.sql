-- name: monthly_summary
SELECT CAST(DATE_TRUNC('month', ts) AS DATE) AS month, COUNT(*) AS n, AVG(target) AS mean_target
FROM observations GROUP BY 1 ORDER BY 1;

-- name: rolling_window
SELECT ts, target, LAG(target, 1) OVER (ORDER BY ts) AS previous_target,
  AVG(target) OVER (ORDER BY ts ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS rolling_mean_7
FROM observations ORDER BY ts;

-- name: top_3_by_month
WITH ranked AS (
 SELECT ts, target, CAST(DATE_TRUNC('month', ts) AS DATE) AS month,
   ROW_NUMBER() OVER (PARTITION BY DATE_TRUNC('month', ts) ORDER BY target DESC, ts) AS rn
 FROM observations
)
SELECT ts, target, month, rn FROM ranked WHERE rn <= 3 ORDER BY month, rn;

-- name: date_offset
SELECT ts, CAST(ts + INTERVAL '7 days' AS DATE) AS week_ahead FROM observations ORDER BY ts;

-- name: median_by_month
SELECT CAST(DATE_TRUNC('month', ts) AS DATE) AS month,
  PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY target) AS median_target
FROM observations GROUP BY 1 ORDER BY 1;

-- name: lagged_change
SELECT ts, target - LAG(target, 7) OVER (ORDER BY ts) AS change_7
FROM observations ORDER BY ts;
