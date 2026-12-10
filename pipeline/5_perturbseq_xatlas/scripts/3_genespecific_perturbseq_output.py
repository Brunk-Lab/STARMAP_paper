#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse
from scipy.stats import norm

# Set up paths and testing parameters
PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR / "output"
CONTROL = "Non-Targeting"
MIN_PERT_CELLS = 10
MIN_CTRL_PER_SAMPLE = 5
BATCH_SIZE = 10000
METHOD = "sample_fixed_effects_OLS_HC3_normal_approximation"


def bh_adjust(pvalues):
    adjusted = np.full(pvalues.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    order = valid[np.argsort(pvalues[valid])]
    scaled = pvalues[order] * len(order) / np.arange(1, len(order) + 1)
    adjusted[order] = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0, 1)
    return adjusted


def aggregate_scores(meta, group_codes, n_groups):
    # Accumulate sums and squared sums for each observed sample-gene group.
    source = pq.ParquetFile(ROOT / "geneset_means.parquet")
    pathways = [name for name in source.schema_arrow.names if name != "cell_id"]
    if not pathways:
        raise ValueError("No pathway columns found.")
    sums = np.zeros((n_groups, len(pathways)), dtype=np.float64)
    sums_of_squares = np.zeros_like(sums)

    offset = 0
    for batch in source.iter_batches(batch_size=BATCH_SIZE):
        table = batch.to_pandas()
        stop = offset + len(table)
        expected = meta["cell_id"].iloc[offset:stop].to_numpy()
        if not np.array_equal(expected, table["cell_id"].to_numpy()):
            raise ValueError("Scores and metadata differ in cell order.")

        values = table[pathways].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite pathway scores encountered.")
        codes = group_codes[offset:stop]
        groups, local_codes = np.unique(codes, return_inverse=True)
        membership = sparse.csr_matrix(
            (np.ones(len(codes)), (local_codes, np.arange(len(codes)))),
            shape=(len(groups), len(codes)),
        )
        sums[groups] += membership @ values
        sums_of_squares[groups] += membership @ (values * values)
        offset = stop
    if offset != len(meta):
        raise ValueError("Scores and metadata differ in row count.")
    return pathways, sums, sums_of_squares


def fit_perturbation(n_pert, n_ctrl, sum_pert, sum_ctrl, sq_pert, sq_ctrl):
    # Fit pathway score ~ perturbation + sample fixed effects.
    total = n_pert + n_ctrl
    weights = n_pert * n_ctrl / total
    sxx = float(weights.sum())
    delta = (weights * (sum_pert / n_pert - sum_ctrl / n_ctrl)).sum(axis=0) / sxx

    fitted_ctrl = (sum_pert + sum_ctrl) / total - (n_pert / total) * delta
    fitted_pert = fitted_ctrl + delta
    rss_pert = np.maximum(sq_pert - 2 * fitted_pert * sum_pert + n_pert * fitted_pert**2, 0)
    rss_ctrl = np.maximum(sq_ctrl - 2 * fitted_ctrl * sum_ctrl + n_ctrl * fitted_ctrl**2, 0)

    # Use leverage-adjusted residuals for HC3 standard errors.
    z_pert = n_ctrl / total
    z_ctrl = -n_pert / total
    h_pert = 1 / total + z_pert**2 / sxx
    h_ctrl = 1 / total + z_ctrl**2 / sxx
    if np.any(h_pert >= 1) or np.any(h_ctrl >= 1):
        raise ValueError("Invalid regression leverage.")
    variance = (
        (z_pert**2 * rss_pert / (1 - h_pert)**2).sum(axis=0)
        + (z_ctrl**2 * rss_ctrl / (1 - h_ctrl)**2).sum(axis=0)
    ) / sxx**2
    se = np.sqrt(np.maximum(variance, 0))
    valid = np.isfinite(se) & (se > 0)
    pvalues = np.full(delta.shape, np.nan)
    pvalues[valid] = 2 * norm.sf(np.abs(delta[valid] / se[valid]))
    return delta, se, pvalues


def main():
    out = ROOT / "perturbed_df.csv"
    if out.exists():
        raise FileExistsError(out)

    meta = pd.read_parquet(ROOT / "cell_metadata.parquet")
    if meta["cell_id"].duplicated().any():
        raise ValueError("Duplicate metadata cell identifiers.")
    for column in ["sample", "gene_target"]:
        meta[column] = meta[column].astype(str)
    if not meta["gene_target"].eq(CONTROL).any():
        raise ValueError(f"Missing exact control label: {CONTROL}")

    pairs = pd.MultiIndex.from_frame(meta[["sample", "gene_target"]])
    group_codes, keys = pd.factorize(pairs, sort=True)
    groups = keys.to_frame(index=False, name=["sample", "gene_target"])
    counts = np.bincount(group_codes, minlength=len(groups))
    pathways, sums, squares = aggregate_scores(meta, group_codes, len(groups))

    # Locate the control group within each sample.
    is_control = groups["gene_target"].eq(CONTROL)
    control_by_sample = pd.Series(groups.index[is_control], index=groups.loc[is_control, "sample"])
    temporary = out.with_suffix(".partial.csv")
    wrote_header = False
    qc = []

    for gene, indices in groups.groupby("gene_target", sort=True).indices.items():
        if gene == CONTROL:
            continue
        matched = groups.loc[indices, "sample"].map(control_by_sample)
        pert = matched.index[matched.notna()].to_numpy()
        ctrl = matched.dropna().to_numpy(dtype=int)
        eligible = counts[ctrl] >= MIN_CTRL_PER_SAMPLE
        pert, ctrl = pert[eligible], ctrl[eligible]
        n_pert, n_ctrl = int(counts[pert].sum()), int(counts[ctrl].sum())
        tested = n_pert >= MIN_PERT_CELLS
        qc.append({
            "gene": gene,
            "n_pert_used": n_pert,
            "n_ctrl_used": n_ctrl,
            "n_samples_used": len(pert),
            "status": "tested" if tested else "too_few_cells",
        })
        if not tested:
            continue

        delta, se, pvalues = fit_perturbation(
            counts[pert].astype(float)[:, None],
            counts[ctrl].astype(float)[:, None],
            sums[pert], sums[ctrl], squares[pert], squares[ctrl],
        )
        result = pd.DataFrame({
            "gene": gene,
            "pathway": pathways,
            "delta": delta,
            "se_hc3": se,
            "ci_low": delta - 1.96 * se,
            "ci_high": delta + 1.96 * se,
            "pval": pvalues,
            "qval": bh_adjust(pvalues),
            "n_pert": n_pert,
            "n_ctrl": n_ctrl,
            "n_samples": len(pert),
            "small_pert_group": n_pert < 50,
            "method": METHOD,
        })
        result.to_csv(temporary, mode="a" if wrote_header else "w",
                      header=not wrote_header, index=False)
        wrote_header = True

    pd.DataFrame(qc).to_csv(ROOT / "perturbation_qc.csv", index=False)
    if not wrote_header:
        raise RuntimeError("No perturbations passed the cell-count threshold.")
    temporary.replace(out)
    config = {
        "control": CONTROL,
        "minimum_perturbed_cells": MIN_PERT_CELLS,
        "minimum_controls_per_sample": MIN_CTRL_PER_SAMPLE,
        "model": "score ~ perturbation + sample fixed effects",
        "standard_errors": "HC3",
        "pvalues": "two-sided asymptotic normal",
        "multiple_testing": "BH across pathways within each gene",
        "interpretation": (
            "Exploratory cell-level inference; samples are adjustment "
            "strata, not assumed independent biological replicates. "
            "Small perturbation groups require caution."
        ),
    }
    (ROOT / "statistics_config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
