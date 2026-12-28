# Current · Dashboard starters

**Private data** · Start with the [Django template](private/README.md) for server-side permissions. The eight examples below remain unauthenticated.

Eight templates share [720 synthetic daily records](solar.csv) across four solar sites. Start with the static overview for a shareable example, Streamlit for Python analysis or Next.js when the underlying ledger needs to stay on the server.

| Template | Example | Preview |
|---|---|---|
| [React + TypeScript](web/main.tsx) | Compare current and previous periods, filter sites and export CSV | [Overview](previews/overview.png) |
| [D3 + JavaScript](web/matrix.js) | Inspect individual days by keyboard or pointer | [Daily matrix](previews/matrix.png) |
| [Apache ECharts + Observable Plot](web/flows.js) | Compare stacked energy flows with a daily scatterplot | [Flows](previews/flows.png) |
| [Next.js + Tailwind CSS](web/portal/app/page.tsx) | Read the ledger on the server and rank sites by value | [Report](previews/report.png) |
| [Streamlit + Plotly](python/app.py) | Explore trends, site mix and detailed records | [Overview](previews/streamlit.png) |
| [Dash](python/dispatch.py) | Update a stacked chart and self-consumption rate with one callback | [Energy flows](previews/dash.png) |
| [Shiny for Python](python/shiny_app.py) | Filter and sort export records | [Explorer](previews/shiny.png) |
| [Shiny for R](r/app.R) | Compare generation with consumption and download daily totals | [Server tests](r/test.R) |

![Portfolio report](previews/report.png)

## Run one example

Start each block at the repository root. Use Node 24, a clean Python 3.12 environment or R with shiny installed. Use the URL printed by your server.

```sh
cd dashboards/web
npm ci
npm run dev
```

Open Overview, Daily matrix or Flows. For the separate Next.js app, run `npm run portal` from the same folder. Keep the ledger in its original location. The report uses a [Card](web/portal/components/card.tsx) adapted from [shadcn/ui](https://ui.shadcn.com/docs/components/card) under its [MIT license](web/portal/components/LICENSE.txt).

For a prebuilt example, extract [dashboard-static.zip](https://github.com/Datascifer/DataScience/releases/download/v1.4.0/dashboard-static.zip), run `python -m http.server 8080 --bind 127.0.0.1` inside the extracted folder and open http://127.0.0.1:8080. The static bundle embeds every row. Use only data that viewers may download.

```sh
cd dashboards
python -m pip install -r python/requirements.txt
python -m streamlit run python/app.py
```

For Dash use `python python/dispatch.py` from dashboards. For Python Shiny change to dashboards/python and run `shiny run shiny_app.py`.

```sh
cd dashboards/r
Rscript -e 'shiny::runApp(".", launch.browser=TRUE)'
```

![Energy flows](previews/flows.png)

## Adapt and test

- Run `python generate.py --seed 42` from dashboards to regenerate the fixture. The [generator](generate.py) overwrites solar.csv. Reference tests assume seed 42.
- Use one row per site per day, sorted by ISO date, with consistent sites and at least 180 contiguous days. Use names starting with a letter, followed by letters, digits, spaces, underscores or hyphens. Reserve “All sites” for the selector.
- Generation equals consumption plus export in kWh. Value in cents equals 18 × consumption plus 7 × export. These illustrative rates exclude costs and incentives. Update [web calculations](web/metrics.js), Python and R labels, the generator and tests together when changing tariffs.
- Trends align consecutive windows by day position. A zero baseline has no percentage change. The portfolio generated 171,339 kWh over the final 30 days. Harbor generated 15,021 kWh over the final seven days.
- From dashboards run `python -m unittest discover -s tests -v`. From dashboards/r run `Rscript test.R`. From dashboards/web run `npm test`, `npm run build` and `npm run build:portal`. For browser tests activate the Python environment, install Chromium with `npx playwright install chromium --only-shell` and run `npm run browser`. The [workflow](../.github/workflows/dashboards.yml) shows the full sequence.

The examples have no authentication. Add access controls before serving private data. Use a production server for hosted deployments.
