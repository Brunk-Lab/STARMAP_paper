#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

# Set up paths and ranking parameters
PROJECT_DIR = Path(__file__).resolve().parent
ROOT = PROJECT_DIR / "output"
BASE_SCORE_DIR = PROJECT_DIR / "data" / "starmap_scores"
RAW_DIR = ROOT / "Parquet_letter_concat_raw"
DYNAMIC_DIR = ROOT / "Parquet_letter_concat_confscale_dynamic"
SCORE_COLUMN = "mutation_density_score_max"
ALPHA = 0.05
MAX_RANK = 500


def clean_trn(series):
    return (
        series.astype("string").str.strip()
        .str.replace(r"_GSEA\.csv$", "", regex=True)
        .str.replace(r"_geneset$", "", regex=True)
        .str.strip()
    )


def load_results():
    results = pd.read_csv(ROOT / "perturbed_df.csv")
    results["gene"] = results["gene"].astype("string").str.strip()
    results["pathway"] = clean_trn(results["pathway"])
    for column in ["pval", "qval"]:
        results[column] = pd.to_numeric(results[column], errors="coerce")
    if results.duplicated(["gene", "pathway"]).any():
        raise ValueError("Duplicate gene/pathway statistical results.")
    valid = (
        results["gene"].notna() & results["gene"].ne("")
        & results["pathway"].notna() & results["pathway"].ne("")
        & results["pval"].between(0, 1) & results["qval"].between(0, 1)
    )
    print(f"Excluded {(~valid).sum()} invalid/missing statistical rows", flush=True)
    return results.loc[valid].copy()


def load_scores(path):
    score = pd.read_csv(path)
    missing = {"trn", SCORE_COLUMN} - set(score)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    score["trn"] = clean_trn(score["trn"])
    score["score_max"] = pd.to_numeric(score[SCORE_COLUMN], errors="coerce")
    valid = score["trn"].notna() & score["trn"].ne("") & np.isfinite(score["score_max"])
    score = score.loc[valid, ["trn", "score_max"]]
    if score.groupby("trn")["score_max"].nunique().gt(1).any():
        raise ValueError(f"Conflicting duplicate scores in {path}")

    score = score.drop_duplicates("trn").sort_values(
        ["score_max", "trn"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    score["starmap_rank_all"] = np.arange(1, len(score) + 1)
    return score


def build_sub(results, score):
    # Rank the intersection of validly tested and STARMAP-scored TRNs.
    sub = results.merge(score, left_on="pathway", right_on="trn",
                        how="inner", validate="one_to_one")
    sub = sub.sort_values(
        ["score_max", "pathway"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    sub["adjusted_rank"] = np.arange(1, len(sub) + 1)
    sub["n_ranked_trns"] = len(sub)
    sub["significant"] = sub["pval"].lt(ALPHA)
    sub["significant_fdr"] = sub["qval"].lt(ALPHA)
    sub["cum_significant"] = sub["significant"].cumsum()
    sub["cum_significant_fdr"] = sub["significant_fdr"].cumsum()
    sub["confidence_raw"] = sub["cum_significant"] / sub["adjusted_rank"]
    sub["confidence"] = sub["confidence_raw"]
    sub["cumulative_precision_fdr"] = sub["cum_significant_fdr"] / sub["adjusted_rank"]
    sub["baseline_precision"] = float(sub["significant"].mean())
    sub["baseline_precision_fdr"] = float(sub["significant_fdr"].mean())
    return sub


def scale_confidence(sub):
    # Apply the legacy scaling to the nominal cumulative precision curve.
    dynamic = sub.loc[sub["confidence_raw"].gt(0)].copy()
    if dynamic.empty:
        return dynamic
    lo = dynamic["confidence_raw"].min()
    hi = dynamic["confidence_raw"].max()
    first_hit = int(dynamic["adjusted_rank"].iloc[0])
    start_value = 1 - min(first_hit / MAX_RANK, 1.0)
    if hi > lo:
        scaled = (dynamic["confidence_raw"] - lo) / (hi - lo) * start_value
    else:
        scaled = np.zeros(len(dynamic))
    dynamic["confidence_scaled_dynamic"] = scaled
    dynamic["confidence"] = scaled
    return dynamic


def summarize(gene, sub):
    hits = sub["significant"]
    return {
        "gene": gene,
        "status": "matched",
        "n_ranked_trns": len(sub),
        "n_significant": int(hits.sum()),
        "n_significant_fdr": int(sub["significant_fdr"].sum()),
        "baseline_precision": sub["baseline_precision"].iloc[0],
        "baseline_precision_fdr": sub["baseline_precision_fdr"].iloc[0],
        "precision_top20": sub.head(20)["significant"].mean(),
        "precision_top50": sub.head(50)["significant"].mean(),
        "precision_top20_fdr": sub.head(20)["significant_fdr"].mean(),
        "precision_top50_fdr": sub.head(50)["significant_fdr"].mean(),
        "average_precision_ordered": float(sub.loc[hits, "confidence_raw"].mean()),
        "n_pert": sub["n_pert"].iloc[0],
        "n_ctrl": sub["n_ctrl"].iloc[0],
    }


def main():
    for directory in (RAW_DIR, DYNAMIC_DIR):
        if any(directory.glob("*.parquet")):
            raise FileExistsError(f"Output parquets already exist: {directory}")
        directory.mkdir(parents=True, exist_ok=True)

    results = load_results()
    letters = results["gene"].str[0].str.upper()
    summary = []
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        raw_tables = []
        dynamic_tables = []
        for gene, gene_df in results.loc[letters.eq(letter)].groupby("gene", sort=True):
            path = BASE_SCORE_DIR / letter / f"{gene}_scores_all_trns.csv"
            if not path.is_file():
                summary.append({"gene": gene, "status": "missing_score_file"})
                continue
            sub = build_sub(gene_df, load_scores(path))
            if sub.empty:
                summary.append({"gene": gene, "status": "no_matched_trns"})
                continue
            raw_tables.append(sub)
            dynamic = scale_confidence(sub)
            if not dynamic.empty:
                dynamic_tables.append(dynamic)
            summary.append(summarize(gene, sub))

        for directory, tables in ((RAW_DIR, raw_tables), (DYNAMIC_DIR, dynamic_tables)):
            if tables:
                pd.concat(tables, ignore_index=True).to_parquet(
                    directory / f"{letter}.parquet", index=False, compression="zstd"
                )
        print(f"Completed {letter}: {len(raw_tables)} proteins", flush=True)

    pd.DataFrame(summary).to_csv(ROOT / "ranking_summary.csv", index=False)


if __name__ == "__main__":
    main()
