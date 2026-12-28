-- Compare within task and budget. Repeated runs at the same seed get equal combined weight.
WITH per_seed AS (
    SELECT task, metric, agent, steps, episodes, seed, AVG(value) AS score
    FROM results
    GROUP BY task, metric, agent, steps, episodes, seed
)
SELECT task, metric, agent, steps, episodes, COUNT(*) AS seeds,
       AVG(score) AS mean_score, MIN(score) AS lowest, MAX(score) AS highest
FROM per_seed
GROUP BY task, metric, agent, steps, episodes
ORDER BY task, steps, episodes, agent;
