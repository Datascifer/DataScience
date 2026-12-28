CREATE INDEX IF NOT EXISTS observations_class ON staging.observations(label);
EXPLAIN SELECT label, AVG(response) FROM staging.observations WHERE label=1 GROUP BY label;
