"""Equivalent pandas and Polars cleaning, feature engineering and aggregation."""
from pathlib import Path
import argparse

import pandas as pd

from data.generate_synthetic import DATA_DIR

SEGMENTS = {"A": "Alpha", "B": "Beta", "C": "Gamma"}


def pandas_workflow(path: Path):
    frame = pd.read_csv(path)
    frame = frame.assign(value=frame["value"].fillna(frame["value"].median()))
    lookup = pd.DataFrame({"segment": list(SEGMENTS), "segment_name": list(SEGMENTS.values())})
    clean = (
        frame.assign(total=lambda d: d["value"] * d["quantity"])
        .merge(lookup, on="segment", validate="many_to_one")
        .sort_values("observation_id")
    )
    summary = clean.groupby("segment_name", as_index=False).agg(
        observations=("total", "size"), mean_value=("value", "mean"),
        total=("total", "sum")
    ).sort_values("segment_name")
    return clean, summary


def polars_workflow(path: Path):
    import polars as pl

    frame = pl.read_csv(path)
    lookup = pl.DataFrame({"segment": list(SEGMENTS), "segment_name": list(SEGMENTS.values())})
    clean = (
        frame.with_columns(pl.col("value").fill_null(pl.col("value").median()))
        .with_columns((pl.col("value") * pl.col("quantity")).alias("total"))
        .join(lookup, on="segment", validate="m:1")
        .sort("observation_id")
    )
    summary = clean.group_by("segment_name").agg(
        pl.len().alias("observations"), pl.col("value").mean().alias("mean_value"),
        pl.col("total").sum().alias("total"),
    ).sort("segment_name")
    return clean, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["pandas", "polars", "all"], default="all")
    parser.add_argument("--input", type=Path, default=DATA_DIR / "preparation.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/preparation"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.backend in ("pandas", "all"):
        clean, summary = pandas_workflow(args.input)
        clean.to_csv(args.output_dir / "pandas_clean.csv", index=False)
        summary.to_csv(args.output_dir / "pandas_summary.csv", index=False)
    if args.backend in ("polars", "all"):
        clean, summary = polars_workflow(args.input)
        clean.write_csv(args.output_dir / "polars_clean.csv")
        summary.write_csv(args.output_dir / "polars_summary.csv")
