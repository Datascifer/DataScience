"""Current • a small solar portfolio with period-over-period comparisons."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Current | Solar analytics", page_icon="☀️", layout="wide")
colors = ["#07877e", "#7670db", "#f3b454", "#65cbb4"]
labels = {
    "generation": "Generation",
    "consumed": "On-site use",
    "exported": "Grid export",
    "cents": "Energy value",
}
df = pd.read_csv(
    Path(__file__).resolve().parents[1] / "solar.csv", parse_dates=["date"]
)
st.caption("CURRENT   /   SYNTHETIC SOLAR PORTFOLIO")
st.title("Solar overview")
a, b, c = st.columns([2, 2, 3])
site = a.selectbox("Site", ["All sites", *df.site.unique()])
n = b.radio("Days", [7, 30, 90], index=1, horizontal=True)
field = c.selectbox("Trend", list(labels), format_func=labels.get)
if site != "All sites":
    df = df.loc[df.site == site]
daily = df.groupby("date")[list(labels)].sum()
current = daily.tail(n)
prior = daily.iloc[-2 * n : -n]
items = df[df.date.isin(current.index)]
st.caption(
    f"{current.index[0]:%b %d} – {current.index[-1]:%b %d, %Y}  ·  Changes compare the previous {n} days"
)
for col, key in zip(st.columns(4), labels):
    now, before = current[key].sum(), prior[key].sum()
    value = f"${(now + 50) // 100:,}" if key == "cents" else f"{now:,} kWh"
    col.metric(
        labels[key], value, f"{now / before - 1:+.1%}" if before else None, border=True
    )
left, right = st.columns([2, 1])
with left.container(border=True):
    st.subheader(labels[field] + " trend")
    plot = pd.DataFrame(
        {
            "Current period": current[field].values,
            "Previous period": prior[field].values,
        },
        index=current.index,
    )
    if field == "cents":
        plot = plot / 100
    fig = px.line(
        plot,
        color_discrete_sequence=colors,
        labels={
            "value": "USD" if field == "cents" else "kWh",
            "date": "",
            "variable": "",
        },
    )
    fig.data[1].line.dash = "dash"
    for trace, series in zip(fig.data, [current, prior]):
        trace.customdata = series.index.strftime("%b %d")
        trace.hovertemplate = "%{customdata} · %{y:,.2f}"
    fig.update_layout(
        height=330,
        margin={"t": 30, "b": 10, "l": 0, "r": 10},
        legend={"orientation": "h", "y": 1.17},
        hovermode="x unified",
    )
    st.plotly_chart(fig)
with right.container(border=True):
    st.subheader("Generation by site")
    mix = items.groupby("site", sort=False, as_index=False).generation.sum()
    fig = px.pie(
        mix,
        values="generation",
        names="site",
        hole=0.68,
        color_discrete_sequence=colors,
    )
    fig.update_layout(
        height=330,
        margin={"t": 10, "b": 10, "l": 10, "r": 10},
        legend={"orientation": "h"},
    )
    st.plotly_chart(fig)
st.subheader("Daily site records")
st.caption(
    "Energy in kWh · Value in US cents at 18¢ per kWh used and 7¢ per kWh exported."
)
st.download_button(
    "Export CSV", items.to_csv(index=False), "current-solar.csv", "text/csv"
)
st.dataframe(items.sort_values("date", ascending=False), hide_index=True)
