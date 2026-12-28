"""Dash starter. Run python python/dispatch.py from dashboards."""

import plotly.express as px
from dash import Dash, Input, Output, dcc, html
from ledger import daily, sites, summary

app = Dash(__name__, title="Current | Energy flows")
app.layout = html.Main(
    [
        html.Small("CURRENT  /  SYNTHETIC SOLAR", style={"color": "#087b73"}),
        html.H1("Energy flows"),
        html.Label("Site", htmlFor="site"),
        dcc.Dropdown(sites, sites[0], id="site", clearable=False),
        html.P("Period"),
        dcc.RadioItems(
            [{"label": f" {n} days  ", "value": n} for n in (7, 30, 90)],
            30,
            id="days",
            inline=True,
        ),
        html.H2(id="total"),
        dcc.Graph(id="flows", config={"displayModeBar": False}),
        html.Small("Daily generation equals on-site use plus grid export."),
    ],
    style={
        "maxWidth": "980px",
        "margin": "4vh auto",
        "padding": "2vw",
        "fontFamily": "system-ui",
        "color": "#172f39",
    },
)


@app.callback(
    Output("total", "children"),
    Output("flows", "figure"),
    Input("site", "value"),
    Input("days", "value"),
)
def update(site, days):
    frame = daily(site, days)
    fig = px.bar(
        frame.rename(columns={"consumed": "On-site use", "exported": "Grid export"}),
        y=["On-site use", "Grid export"],
        labels={"value": "kWh", "variable": "", "date": ""},
        color_discrete_sequence=["#07877e", "#afa9ee"],
        template="plotly_white",
    )
    fig.update_layout(
        legend_orientation="h",
        hovermode="x unified",
        margin={"t": 10, "l": 10, "r": 10, "b": 20},
    )
    return summary(frame), fig


if __name__ == "__main__":
    app.run()
