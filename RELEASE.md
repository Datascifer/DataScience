# DataScience v1.2.0

[Dashboard guide and previews](https://github.com/Datascifer/DataScience/blob/v1.2.0/dashboards/README.md) · [Architecture](https://github.com/Datascifer/DataScience/blob/v1.2.0/docs/architecture.md)

Eight templates share one synthetic solar ledger with four sites and 180 days.

- Serve dashboard-static.zip over HTTP for the React overview, D3 matrix and Observable Plot / Apache ECharts energy charts. Extract the archive first.
- Use the full source for the Next.js report with Tailwind CSS and a shadcn/ui Card, Streamlit, Dash and both Python and R Shiny examples.
- Run the included fixture, calculation, browser and reactive server tests before adapting the templates.

The browser bundle contains the sample data. Use public data only. To verify both archives, download SHA256SUMS and run `sha256sum -c SHA256SUMS` from the download directory.
