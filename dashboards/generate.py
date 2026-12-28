"""Build a synthetic, gap-free daily solar energy ledger."""

import argparse
import csv
from datetime import date, timedelta
from math import sin
from pathlib import Path
from random import Random


def generate(seed=42):
    rng = Random(seed)
    for i in range(180):
        day = date(2026, 1, 1) + timedelta(days=i)
        sun = 4.6 + 0.55 * sin(i / 12) + rng.uniform(-1.2, 1.2)
        for site, kw in [
            ("Harbor", 420),
            ("Summit", 310),
            ("Orchard", 240),
            ("Meadow", 170),
        ]:
            kwh = round(kw * sun * rng.uniform(0.8, 1.1))
            used = min(
                kwh,
                round(kw * rng.uniform(2.5, 4.2) * (0.7 if day.weekday() > 4 else 1)),
            )
            yield (
                day.isoformat(),
                site,
                kwh,
                used,
                kwh - used,
                used * 18 + (kwh - used) * 7,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    with Path(__file__).with_name("solar.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["date", "site", "generation", "consumed", "exported", "cents"])
        writer.writerows(generate(parser.parse_args().seed))
