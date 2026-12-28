"""Shared daily totals for the Python dashboards."""

from pathlib import Path

import pandas as pd

data = pd.read_csv(
    Path(__file__).resolve().parents[1] / "solar.csv", parse_dates=["date"]
)
sites = ["All sites", *data.site.unique()]
fields = ["generation", "consumed", "exported", "cents"]


def daily(site, days):
    if site not in sites or days not in (7, 30, 90):
        raise ValueError("Unknown site or time window")
    rows = data if site == sites[0] else data[data.site == site]
    return rows.groupby("date")[fields].sum().tail(days)


def summary(frame):
    total = frame.generation.sum()
    used = frame.consumed.sum()
    share = f"{used / total:.1%}" if total else "n/a"
    return f"{total:,} kWh generated · {share} used on site"
