-- Named SQLite-compatible SQL shortcuts. Metadata is for analysis only; never a predictor.
-- name: select_filter_order_limit
SELECT row_id, group_id, x1, x2, target
FROM observations WHERE target >= :min_target
ORDER BY target DESC, row_id LIMIT 10;

-- name: aggregate_group_having
SELECT group_id, COUNT(*) AS n, ROUND(AVG(target), 4) AS mean_target,
       MIN(target) AS min_target, MAX(target) AS max_target
FROM observations GROUP BY group_id HAVING COUNT(*) >= :min_rows
ORDER BY mean_target DESC, group_id;

-- name: null_audit
SELECT COUNT(*) AS rows_total, COUNT(x1) AS nonnull_x1,
       COUNT(*) - COUNT(x1) AS missing_x1,
       ROUND(1.0 * (COUNT(*) - COUNT(x1)) / NULLIF(COUNT(*), 0), 4) AS missing_fraction
FROM observations;

-- name: case_and_coalesce
SELECT row_id, group_id, x1, COALESCE(x1, 0) AS x1_zero_for_demonstration,
       CASE WHEN target >= 0 THEN 'nonnegative' ELSE 'negative' END AS target_band
FROM observations ORDER BY row_id LIMIT 20;

-- name: inner_join
SELECT o.row_id, o.group_id, g.segment, o.target
FROM observations o JOIN groups g ON o.group_id = g.group_id
ORDER BY o.row_id LIMIT 20;

-- name: left_join_missing
SELECT g.group_id, g.segment, COUNT(o.row_id) AS matched_rows
FROM groups g LEFT JOIN observations o ON g.group_id = o.group_id
GROUP BY g.group_id, g.segment ORDER BY g.group_id;

-- name: cte_derived_metrics
WITH group_means AS (
    SELECT group_id, AVG(target) AS avg_target FROM observations GROUP BY group_id
)
SELECT o.row_id, o.group_id, o.target, m.avg_target, o.target-m.avg_target AS centered_target
FROM observations o JOIN group_means m ON o.group_id=m.group_id
ORDER BY o.row_id LIMIT 20;

-- name: rank_within_group
SELECT row_id, group_id, target,
       ROW_NUMBER() OVER (PARTITION BY group_id ORDER BY target DESC, row_id) AS row_number,
       DENSE_RANK() OVER (PARTITION BY group_id ORDER BY target DESC) AS target_rank
FROM observations ORDER BY group_id, row_number;

-- name: running_and_lag
SELECT row_id, group_id, target,
       LAG(target) OVER (PARTITION BY group_id ORDER BY row_id) AS previous_row_target,
       AVG(target) OVER (PARTITION BY group_id ORDER BY row_id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rolling_3_row_mean
FROM observations ORDER BY group_id, row_id;

-- name: conditional_aggregation
SELECT group_id, COUNT(*) AS n,
       SUM(CASE WHEN is_outlier=1 THEN 1 ELSE 0 END) AS injected_outliers,
       SUM(CASE WHEN x1 IS NULL THEN 1 ELSE 0 END) AS missing_x1
FROM observations GROUP BY group_id ORDER BY group_id;

-- name: exists_subquery
SELECT g.group_id, g.segment FROM groups g
WHERE EXISTS (SELECT 1 FROM observations o WHERE o.group_id=g.group_id AND o.target>=:min_target)
ORDER BY g.group_id;

-- name: distinct_union
SELECT group_id FROM observations WHERE x1 IS NULL
UNION
SELECT group_id FROM observations WHERE is_outlier=1
ORDER BY group_id;

-- name: explain_index
EXPLAIN QUERY PLAN SELECT row_id, target FROM observations WHERE group_id=:group_id ORDER BY row_id;
