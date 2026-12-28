# DataScience architecture

[Interactive GitDiagram](https://gitdiagram.com/datascifer/datascience) · [Repository README](../README.md)

GitDiagram's interactive graph links components to their source on GitHub.
It was generated from the published repository's default branch. It can be
cached and may not include draft branches; use its Regenerate control after
substantial changes to the default branch. The ASCII map below is maintained
with this repository and works offline, on terminals, and in plain-text viewers.

## Phase I: Data, exploration and modeling

```text
                    +---------------------------+
                    |    INPUT DATA / FIXTURES  |
                    +-------------+-------------+
                                  |
                 +----------------+----------------+
                 |                                 |
      +----------v-----------+          +----------v-----------+
      | generate_synthetic.py|          |   User-supplied CSV  |
      | NumPy / deterministic|          |   matching schema    |
      +----------+-----------+          +----------+-----------+
                 |                                 |
                 v                                 |
      +----------------------+                     |
      | data/synthetic/*.csv |                     |
      +----------+-----------+                     |
                 +----------------+----------------+
                                  |
                                  v
                   +-----------------------------+
                   | pandas / Polars / R readers |
                   | Independent analysis paths  |
                   +--------------+--------------+
                                  |
          +-----------------------+-----------------------+
          |                       |                       |
          v                       v                       v
 +----------------+      +----------------+     +--------------------+
 | PREPARATION    |      | VISUALIZATION  |     | MODELING           |
 | pandas / Polars|      | 1, 2, 3, 4 vars|     | regression         |
 | clean / join   |      | Python / R     |     | clustering + PCA   |
 | aggregate      |      | plot helpers   |     | scikit-learn / R    |
 +--------+-------+      +--------+-------+     +----------+---------+
          |                       |                        |
          +-----------------------+------------------------+
                                  |
                                  v
                   +-----------------------------+
                   | outputs/ (local, ignored)   |
                   | CSV metrics, PNG, HTML      |
                   +-----------------------------+

       tests/test_templates.py verifies data, model and plot behavior
```

The preparation path is optional; visualization and modeling templates can
read their scenario CSVs directly. The modeling examples use scikit-learn;
R implements visualization and clustering counterparts. The Python-only
regression analysis compares held-out additive and interaction-aware models.

## Navigation

| Component | Entry point | Output |
|---|---|---|
| Data generation | [data/generate_synthetic.py](../data/generate_synthetic.py) | Six deterministic CSV datasets |
| Data preparation | [data/preparation.py](../data/preparation.py) | Cleaned and aggregated CSV data |
| Exploration | [visualization/](../visualization/) | Static PNG and interactive offline Plotly HTML |
| Modeling | [analysis/](../analysis/) | Model metrics, cluster assignments and diagnostics |
| Python plotting helpers | [visualization/common.py](../visualization/common.py) | Shared plot-export and CLI helpers |
| R plotting helpers | [visualization/r_helpers.R](../visualization/r_helpers.R) | Shared fixture reading and image output |
| Verification | [tests/test_templates.py](../tests/test_templates.py) | Reproducibility, model and plotting tests |

Do not treat a diagram as evidence of real-world model quality or causal
relationships. See the code and fixture dictionaries for exact details.
