-- SQLite, outputs/vii/runs.db. Select by validation loss within a seed.
WITH ranked AS (
  SELECT *, ROW_NUMBER() OVER (PARTITION BY seed ORDER BY validation_loss, rowid) AS rank_id
  FROM runs
)
SELECT seed, lr, validation_loss, accuracy, logistic, accuracy-logistic AS accuracy_gain
FROM ranked WHERE rank_id=1 ORDER BY seed;
