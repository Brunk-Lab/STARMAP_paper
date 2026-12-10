#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scanpy as sc
from scipy import sparse

# Set up paths and scoring parameters
PROJECT_DIR = Path(__file__).resolve().parent
OUT = PROJECT_DIR / "output"
H5AD = PROJECT_DIR / "data" / "downloads" / "HCT116_filtered_dual_guide_cells.h5ad"
GENESET_DIR = PROJECT_DIR / "data" / "trn_gene_sets"
CHUNK_SIZE = 5000
TARGET_SUM = 10000.0
MIN_MATCHED_GENES = 10


def read_genes(path):
    table = pd.read_csv(path, dtype="string")
    table = table.loc[:, ~table.columns.astype(str).str.startswith("Unnamed:")]
    if "0" in table.columns:
        column = "0"
    elif table.shape[1] == 1:
        column = table.columns[0]
    else:
        raise ValueError(f"Cannot identify the gene column in {path}")

    genes = table[column].dropna().str.strip()
    return list(dict.fromkeys(genes[genes.ne("")]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    score_file = OUT / "geneset_means.parquet"
    metadata_file = OUT / "cell_metadata.parquet"
    for path in (score_file, metadata_file):
        if path.exists():
            raise FileExistsError(path)

    adata = sc.read_h5ad(H5AD, backed="r")
    writer = None
    try:
        # Keep cells that pass the guide filter.
        if not adata.var_names.is_unique or not adata.obs_names.is_unique:
            raise ValueError("Expression gene and cell identifiers must be unique.")
        meta = adata.obs.copy()
        missing = {"gene_target", "sample", "pass_guide_filter"} - set(meta)
        if missing:
            raise ValueError(f"Missing metadata columns: {sorted(missing)}")
        keep = meta["pass_guide_filter"].eq(True).to_numpy()
        if meta.loc[keep, ["gene_target", "sample"]].isna().any().any():
            raise ValueError("Passing cells have missing gene or sample labels.")
        selected = np.flatnonzero(keep)
        if not len(selected):
            raise ValueError("No cells passed the guide filter.")

        # Give each matched gene equal weight within its TRN.
        files = sorted(GENESET_DIR.glob("*_geneset.csv"))
        if not files:
            raise FileNotFoundError(f"No gene-set files in {GENESET_DIR}")
        gene_index = pd.Index(adata.var_names)
        pathways, rows, columns, values, coverage = [], [], [], [], []
        for path in files:
            genes = read_genes(path)
            positions = gene_index.get_indexer(genes)
            matched = positions[positions >= 0]
            n_matched = len(matched)
            included = n_matched >= MIN_MATCHED_GENES
            coverage.append({
                "pathway": path.stem,
                "n_input_genes": len(genes),
                "n_matched_genes": n_matched,
                "fraction_matched": n_matched / len(genes) if genes else 0.0,
                "included": included,
                "missing_genes": ";".join(
                    gene for gene, pos in zip(genes, positions) if pos < 0
                ),
            })
            if included:
                columns.extend([len(pathways)] * n_matched)
                rows.extend(matched)
                values.extend([1.0 / n_matched] * n_matched)
                pathways.append(path.stem)

        pd.DataFrame(coverage).to_csv(OUT / "geneset_coverage.csv", index=False)
        if not pathways:
            raise ValueError("No gene sets passed the coverage requirement.")
        weights = sparse.csc_matrix(
            (values, (rows, columns)),
            shape=(adata.n_vars, len(pathways)),
            dtype=np.float32,
        )

        # Normalize each cell, log-transform, and average over matched genes.
        raw_totals = np.empty(len(selected), dtype=np.float64)
        temporary = score_file.with_suffix(".partial.parquet")
        for start in range(0, len(selected), CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, len(selected))
            cell_rows = selected[start:stop]
            block = sparse.csr_matrix(adata[cell_rows, :].X, dtype=np.float32)
            if not np.isfinite(block.data).all() or (block.data < 0).any():
                raise ValueError("Expected finite, nonnegative counts.")
            if not np.allclose(block.data, np.rint(block.data)):
                raise ValueError("Expected raw counts in adata.X.")
            totals = np.asarray(block.sum(axis=1)).ravel()
            if (totals <= 0).any():
                raise ValueError("A selected cell has zero total counts.")
            raw_totals[start:stop] = totals
            block = block.multiply((TARGET_SUM / totals)[:, None]).tocsr()
            np.log1p(block.data, out=block.data)

            scores = (block @ weights).toarray().astype(np.float32, copy=False)
            chunk = pd.DataFrame(scores, columns=pathways)
            chunk.insert(0, "cell_id", adata.obs_names[cell_rows].astype(str))
            table = pa.Table.from_pandas(chunk, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
            writer.write_table(table)
            if start == 0 or stop % 100000 == 0 or stop == len(selected):
                print(f"Scored {stop:,}/{len(selected):,} cells", flush=True)

        writer.close()
        writer = None
        temporary.replace(score_file)

        # Save matching metadata in score-file order.
        selected_meta = meta.iloc[selected].rename_axis("cell_id").reset_index()
        selected_meta["cell_id"] = selected_meta["cell_id"].astype(str)
        selected_meta["raw_total_counts_recomputed"] = raw_totals
        selected_meta.to_parquet(metadata_file, index=False, compression="zstd")
        config = {
            "h5ad": str(H5AD),
            "geneset_dir": str(GENESET_DIR),
            "normalization_target": TARGET_SUM,
            "transformation": "log1p after per-cell normalization",
            "score": "mean over matched genes",
            "minimum_matched_genes": MIN_MATCHED_GENES,
            "chunk_size": CHUNK_SIZE,
            "n_cells": len(selected),
            "n_genesets": len(pathways),
        }
        (OUT / "scoring_config.json").write_text(json.dumps(config, indent=2))
    finally:
        if writer is not None:
            writer.close()
        adata.file.close()


if __name__ == "__main__":
    main()
