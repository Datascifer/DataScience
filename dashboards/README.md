# Current · Solar dashboards

Three starter interfaces share a seeded, synthetic ledger of four solar sites, 180 days and 720 rows. No API keys or database are required. The static browser bundle embeds the CSV at build time. Only use data that every viewer may read.

| Template | Start here | What to reuse |
|---|---|---|
| React + TypeScript | [Overview](web/main.tsx) | Metric cards, comparison trends, site mix, accessible table and CSV export |
| D3 + JavaScript | [Daily matrix](web/matrix.js) | Calendar heatmap, keyboard inspection and ranked site contributions |
| Streamlit + Plotly | [Python dashboard](python/app.py) | pandas aggregation, native controls, interactive charts and CSV download |

![React portfolio overview](previews/overview.png)

## Run the web templates

Use Node 24. From the repository root run the following commands.

```sh
cd dashboards/web
npm ci
npm run dev
```

Open the printed URL. Select a card to change the chart, choose 7, 30 or 90 days and use **Export CSV** to save the filtered site records. Open **Daily matrix** to inspect the last 180 days. It has its own filters and exports the selected sites for the full matrix period. Use Tab or hover to inspect a date. Small screens scroll horizontally within the plot and table. [Mobile preview](previews/mobile.png).

![D3 daily heatmap](previews/matrix.png)

Run `npm test`, then `npm run build` for TypeScript checks and the production bundle. Serve the complete dist directory using a static HTTP server. For browser tests run `npx playwright install chromium --only-shell` followed by `npm run browser`. The [workflow](../.github/workflows/dashboards.yml) also provides a dashboard-static build artifact.

## Run the Python template

Use a clean Python 3.12 environment. Run from dashboards so Streamlit reads the local theme.

```sh
cd dashboards
python -m pip install -r python/requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run python/app.py
```

![Streamlit and Plotly](previews/streamlit.png)

## Customize the examples

- Run `python generate.py --seed 42` inside dashboards to rebuild [solar.csv](solar.csv). Back up custom data first. The [generator](generate.py) overwrites the file. The reference tests assume seed 42.
- Supply one record per site per calendar day, sorted by ISO date, with a consistent set of sites and at least 180 contiguous days. Use simple alphanumeric site names beginning with a letter. The web parser also accepts spaces, underscores and hyphens. The Python example assumes the supplied schema is trusted.
- Generation equals consumption plus export in whole kWh. Value in cents equals 18 × consumption plus 7 × export. These are illustrative rates. Value excludes costs, incentives and other tariffs. Change the generator, [shared JavaScript metrics](web/metrics.js), display copy and tests together for another tariff.
- Trends align consecutive periods by day position. A previous total of zero has no percentage change. Cards round USD to whole dollars. CSV files retain cents. For the default 30 days, expect 171,339 kWh generated and 102,873 kWh used on site.
- Change the [web styles](web/style.css) and [Streamlit theme](.streamlit/config.toml) independently. For a different domain, replace the metrics, units and labels in both runtimes.
