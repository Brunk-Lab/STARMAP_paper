#!/usr/bin/env python3

import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parent

SOURCES = {
    "standard": Path(
        "standard"
    ),
    "linear": Path(
        "linear"
    ),
}


def calculate_r2(sub):
    values = (
        sub[["adjusted_rank", "confidence"]]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .sort_values("adjusted_rank", kind="stable")
    )

    x = values["adjusted_rank"].to_numpy(dtype=float) + 1
    y = values["confidence"].to_numpy(dtype=float)

    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan

    x_origin = x.min()

    def exp_decay(x, a, b, c):
        return a * np.exp(-b * (x - x_origin)) + c

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)

            params, _ = curve_fit(
                exp_decay,
                x,
                y,
                p0=[np.ptp(y), 1.0 / np.ptp(x), np.min(y)],
                bounds=(
                    [0, 0, -np.inf],
                    [np.inf, np.inf, np.inf],
                ),
                maxfev=50000,
            )

        value = r2_score(y, exp_decay(x, *params))
        return value if np.isfinite(value) else np.nan

    except (RuntimeError, ValueError, FloatingPointError):
        return np.nan


def main():
    for name, source in SOURCES.items():
        destination = ROOT / name

        # Once local copies exist, subsequent runs use those copies.
        if not destination.exists():
            if not source.is_dir() or not list(source.glob("*.parquet")):
                raise FileNotFoundError(f"No Parquet files in {source}")

            shutil.copytree(source, destination)

        files = sorted(destination.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No Parquet files in {destination}")

        results = []
        seen = set()

        for path in files:
            df = pd.read_parquet(
                path,
                columns=["gene", "adjusted_rank", "confidence"],
            )

            for protein, sub in df.groupby("gene", sort=True):
                if protein in seen:
                    raise ValueError(
                        f"{name}: {protein} appears in multiple files"
                    )

                seen.add(protein)
                results.append({
                    "protein": protein,
                    "r^2": calculate_r2(sub),
                })

            print(f"{name}: finished {path.name}", flush=True)

        result = pd.DataFrame(results, columns=["protein", "r^2"])
        result.to_csv(ROOT / f"{name}_r2.csv", index=False)

        print(
            f"{name}: saved {len(result)} proteins; "
            f"{result['r^2'].notna().sum()} valid R² values",
            flush=True,
        )


if __name__ == "__main__":
    main()
