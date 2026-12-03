#!/usr/bin/env python
"""Recompute kBET as scIB defines it on the saved embeddings, without training again.

The benchmark stored, as "kBET", the mean of every number that scib_metrics.kbet returns: the acceptance rate,
the chi-square statistic of each cell and the p-value of each cell. That value is not kBET.

For each saved embedding (<run>_<method>_embedding.npy), this script:
  1. builds a 90-neighbour graph with pynndescent on the CPU (KBET_N_NEIGHBORS, as in _run_experiments.py);
  2. runs scib_metrics.kbet_per_label with the batch key of the task and the cell type as label.
The score is the mean over cell types of the kBET acceptance rate: higher is better. kbet_per_label skips cell
types with fewer than 10 cells or a single batch, and gives 0 to cell types split into too many small components.

Cell order. Benchmark runs: batch and cell type come from the .h5ad exported with the embeddings, whose rows are
the rows of the .npy. Hyperparameter sweeps have no .h5ad: --obs-config rebuilds the cells with
load_and_prepare_data, and --check-old compares the old kBET value of one embedding to the stored one.

Outputs, in each experiment folder:
  kbet_per_label/<run>_<method>.json       score, cell counts and time of one embedding
  kbet_per_label/<run>_<method>_labels.csv score of each cell type
  kbet_per_label_all_repetitions.csv       one row per run and method
  kbet_per_label_summary.csv               mean, std and count over repetitions, per variant and method
The metrics_summary_*.csv files of the benchmark are not modified.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# The GPU is shared: kBET and the neighbour search run on the CPU only.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
KBET_N_NEIGHBORS = 90
NEIGHBORS_SEED = 0
METHODS = ("combat", "fastmnn", "harmony", "scanorama", "scanvi", "scvi", "conftr")
H5AD_SUFFIX = "_adata_processed_batch_embeddings.h5ad"
OUT_DIRNAME = "kbet_per_label"
RUN_RE = re.compile(r"_rep(?P<repeat>\d+)_seed(?P<seed>\d+)$")


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def obs_cache_path(exp_dir: Path, run: str) -> Path:
    return exp_dir / OUT_DIRNAME / f"{run}_obs.npz"


def cache_obs_from_h5ad(exp_dir: Path, run: str) -> Path:
    """Save the batch and cell type of each row of the run, in the row order of the embeddings."""
    import anndata as ad
    import numpy as np

    out = obs_cache_path(exp_dir, run)
    if out.exists():
        return out
    adata = ad.read_h5ad(exp_dir / f"{run}{H5AD_SUFFIX}", backed="r")
    config = adata.uns["integration_config"]
    if isinstance(config, str):
        config = json.loads(config)
    batches = adata.obs[config["batch_key"]].astype(str).to_numpy()
    labels = adata.obs[config["cell_type_col"]].astype(str).to_numpy()
    adata.file.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, batches=batches.astype("U"), labels=labels.astype("U"), batch_key=config["batch_key"])
    return out


def cache_obs_from_config(exp_dir: Path, runs: list[str], config_file: Path, experiment: str) -> None:
    """Hyperparameter sweeps: rebuild the cells with the preprocessing of the benchmark (same rows for all runs)."""
    import numpy as np

    sys.path.insert(0, str(ROOT / "src"))
    from clear_integration.paper._run_experiments import json_args, load_and_prepare_data

    payload = json.loads(config_file.read_text())
    config = json_args(payload, experiment, config_file.parent)
    adata = load_and_prepare_data(config)
    batches = adata.obs[config.batch_key].astype(str).to_numpy()
    labels = adata.obs[config.cell_type_col].astype(str).to_numpy()
    for run in runs:
        out = obs_cache_path(exp_dir, run)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, batches=batches.astype("U"), labels=labels.astype("U"), batch_key=config.batch_key)


def discover_runs(exp_dir: Path) -> list[tuple[str, str]]:
    """(run, method) pairs that have an embedding."""
    pairs = []
    for npy in sorted(exp_dir.glob("*_embedding.npy")):
        stem = npy.name.removesuffix("_embedding.npy")
        for method in METHODS:
            if stem.endswith(f"_{method}"):
                pairs.append((stem.removesuffix(f"_{method}"), method))
                break
    return pairs


def job_paths(exp_dir: Path, run: str, method: str) -> tuple[Path, Path, Path]:
    out_dir = exp_dir / OUT_DIRNAME
    return (
        exp_dir / f"{run}_{method}_embedding.npy",
        out_dir / f"{run}_{method}.json",
        out_dir / f"{run}_{method}_labels.csv",
    )


def run_job(exp_dir: str, run: str, method: str) -> dict:
    """kBET of one embedding. Runs in a worker process."""
    import numpy as np
    import pandas as pd
    import scib_metrics as sm

    logging.getLogger("scib_metrics").setLevel(logging.WARNING)
    exp_dir = Path(exp_dir)
    npy, out_json, out_labels = job_paths(exp_dir, run, method)
    obs = np.load(obs_cache_path(exp_dir, run))
    X = np.load(npy).astype(np.float32, copy=False)
    batches, labels = obs["batches"], obs["labels"]
    if X.shape[0] != batches.shape[0]:
        raise ValueError(f"{npy.name}: {X.shape[0]} rows but {batches.shape[0]} cells in the obs cache")

    batch_codes = pd.Categorical(batches).codes
    label_codes = pd.Categorical(labels)
    t0 = time.perf_counter()
    nn = sm.nearest_neighbors.pynndescent(X, n_neighbors=KBET_N_NEIGHBORS, random_state=NEIGHBORS_SEED)
    t_nn = time.perf_counter() - t0
    score, per_label = sm.kbet_per_label(nn, batch_codes, np.asarray(label_codes.codes), return_df=True)
    t_kbet = time.perf_counter() - t0 - t_nn

    per_label = per_label.rename(columns={"cluster": "label_code"})
    per_label["cell_type"] = [label_codes.categories[int(c)] for c in per_label["label_code"]]
    per_label["n_cells"] = [int((label_codes.codes == int(c)).sum()) for c in per_label["label_code"]]
    per_label.to_csv(out_labels, index=False)

    match = RUN_RE.search(run)
    result = {
        "experiment_dir": os.path.relpath(exp_dir, ROOT.parent),
        "run": run,
        "variant": RUN_RE.sub("", run),
        "repeat": int(match["repeat"]) if match else None,
        "seed": int(match["seed"]) if match else None,
        "method": method,
        "kBET": float(score),
        "n_cells": int(X.shape[0]),
        "n_batches": int(len(np.unique(batch_codes))),
        "n_labels": int(len(label_codes.categories)),
        "n_labels_skipped": int(per_label["kBET"].isna().sum()),
        "n_labels_zero": int((per_label["kBET"] == 0).sum()),
        "n_neighbors": KBET_N_NEIGHBORS,
        "neighbors_seed": NEIGHBORS_SEED,
        "seconds_neighbors": round(t_nn, 1),
        "seconds_kbet": round(t_kbet, 1),
    }
    write_json_atomic(out_json, result)
    return result


def check_old_value(exp_dir: Path, run: str, method: str, stored: float, n_neighbors: int = 30) -> None:
    """Recompute the old stored value (mean of all the numbers of sm.kbet) to confirm the cell order."""
    import numpy as np
    import pandas as pd
    import scib_metrics as sm

    npy, _, _ = job_paths(exp_dir, run, method)
    obs = np.load(obs_cache_path(exp_dir, run))
    X = np.load(npy).astype(np.float32, copy=False)
    nn = sm.nearest_neighbors.pynndescent(X, n_neighbors=n_neighbors, random_state=42)
    acc, stats, pvals = sm.kbet(nn, pd.Categorical(obs["batches"]).codes)
    old = float(np.nanmean(np.concatenate([[acc], np.ravel(stats), np.ravel(pvals)])))
    print(f"Order check {run}_{method}: recomputed old kBET {old:.4f}, stored {stored:.4f}")
    if not np.isclose(old, stored, rtol=0.02):
        raise SystemExit("The old kBET does not match: the cell order of the obs cache is wrong.")


def aggregate(exp_dir: Path) -> None:
    import pandas as pd

    rows = [json.loads(p.read_text()) for p in sorted((exp_dir / OUT_DIRNAME).glob("*.json"))]
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(["variant", "method", "repeat"], na_position="first")
    df.to_csv(exp_dir / "kbet_per_label_all_repetitions.csv", index=False, float_format="%.6f")
    summary = (
        df.groupby(["variant", "method"])["kBET"].agg(kBET_mean="mean", kBET_std="std", n_runs="count").reset_index()
    )
    summary.to_csv(exp_dir / "kbet_per_label_summary.csv", index=False, float_format="%.6f")
    print(f"{os.path.relpath(exp_dir, ROOT.parent)}: {len(df)} embeddings, summary of {len(summary)} variant x method")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exp_dirs", nargs="+", type=Path, help="Experiment folders with *_embedding.npy files.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8, help="Numba/BLAS threads per worker.")
    parser.add_argument("--only", nargs="*", default=None, help="Run only these <run>_<method> names (pilot).")
    parser.add_argument("--obs-config", type=Path, help="Config JSON to rebuild the cells (folders without .h5ad).")
    parser.add_argument("--obs-experiment", help="Experiment of --obs-config whose preprocessing is used.")
    parser.add_argument("--check-old", nargs=3, metavar=("RUN", "METHOD", "STORED"),
                        help="Before running, compare the old kBET of one embedding with its stored value.")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    for var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    exp_dirs = [p.resolve() for p in args.exp_dirs]

    jobs = []
    for exp_dir in exp_dirs:
        pairs = discover_runs(exp_dir)
        if not pairs:
            print(f"WARNING: no embeddings in {exp_dir}")
            continue
        (exp_dir / OUT_DIRNAME).mkdir(exist_ok=True)
        runs = sorted({run for run, _ in pairs})
        if args.obs_config:
            missing = [run for run in runs if not obs_cache_path(exp_dir, run).exists()]
            if missing:
                cache_obs_from_config(exp_dir, missing, args.obs_config.resolve(), args.obs_experiment)
        else:
            for run in runs:
                cache_obs_from_h5ad(exp_dir, run)
        if args.check_old and args.check_old[0] in runs:
            check_old_value(exp_dir, args.check_old[0], args.check_old[1], float(args.check_old[2]))
        for run, method in pairs:
            if args.only is not None and f"{run}_{method}" not in args.only:
                continue
            if not job_paths(exp_dir, run, method)[1].exists():
                jobs.append((exp_dir, run, method))

    if not args.aggregate_only and jobs:
        # Largest embeddings first, so that the long jobs do not end up alone at the end.
        jobs.sort(key=lambda j: job_paths(*j)[0].stat().st_size, reverse=True)
        print(f"{len(jobs)} embeddings to score with {args.workers} workers x {args.threads} threads", flush=True)
        failed = 0
        # spawn: the parent may already hold numba/JAX threads (check-old, obs rebuild), which fork would copy.
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_job, str(e), r, m): (e, r, m) for e, r, m in jobs}
            for done, future in enumerate(as_completed(futures), start=1):
                exp_dir, run, method = futures[future]
                try:
                    res = future.result()
                    print(f"[{done}/{len(jobs)}] {exp_dir.parent.name}/{run}_{method}: kBET={res['kBET']:.4f} "
                          f"({res['n_cells']} cells, nn {res['seconds_neighbors']}s, kbet {res['seconds_kbet']}s, "
                          f"skipped {res['n_labels_skipped']}/{res['n_labels']} labels)", flush=True)
                except Exception:
                    failed += 1
                    print(f"[{done}/{len(jobs)}] FAILED {exp_dir}/{run}_{method}\n{traceback.format_exc()}", flush=True)
        if failed:
            print(f"{failed} embeddings failed; run the same command again to retry them.")

    for exp_dir in exp_dirs:
        aggregate(exp_dir)


if __name__ == "__main__":
    main()
