#!/usr/bin/env python
"""Measure one integration method once, alone in a fresh process. Started by paper/run_performance.py.

A fresh process gives each method its own memory high-water marks. The clock covers only the method
call: data loading and preprocessing are shared by all methods and stay outside.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--config-file", type=Path, required=True)
parser.add_argument("--experiment", required=True)
parser.add_argument("--method", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--output-json", type=Path, required=True)
parser.add_argument("--work-dir", type=Path, required=True)
parser.add_argument("--cache-dir", type=Path, required=True)
parser.add_argument("--threads", type=int, default=16)
parser.add_argument("--fixed-epochs", type=int, default=40)
parser.add_argument("--subset-cells", type=int, default=0, help="For smoke tests only.")
args = parser.parse_args()

# The same CPU budget for every method. It must be set before numpy is imported.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = str(args.threads)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import resource

import numpy as np
import psutil
import torch

from clear_integration.paper._run_experiments import (
    METHOD_REGISTRY,
    apply_single_value_hyperparams,
    json_args,
    load_and_prepare_data_cached,
    set_global_seeds,
)

# Arms of the conformal-loss comparison: same data, batch size and fixed number of epochs.
ARMS = {"clear_fixed_epochs": True, "cvae_fixed_epochs": False}


def proc_pss(pid: int) -> int:
    for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
        if line.startswith("Pss:"):
            return int(line.split()[1]) * 1024
    raise ValueError(f"No Pss for process {pid}")


class Sampler(threading.Thread):
    """Peak memory of the whole process tree, including R, and how busy the machine is."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.process = psutil.Process()
        self.stop_flag = threading.Event()
        self.peak_pss = 0
        self.gpu_util, self.other_gpu_mib = [], []

    def _tree(self):
        return [self.process, *self.process.children(recursive=True)]

    def _sample_memory(self) -> list[int]:
        # PSS, not RSS: summing RSS counts pages shared with forked data-loader workers several times,
        # which would penalize methods that use workers.
        pids, pss = [], 0
        for proc in self._tree():
            try:
                pss += proc_pss(proc.pid)
                pids.append(proc.pid)
            except (psutil.Error, OSError, ValueError):
                pass
        self.peak_pss = max(self.peak_pss, pss)
        return pids

    def _sample_gpu(self, pids: list[int]) -> None:
        try:
            query = ["nvidia-smi", "--format=csv,noheader,nounits", "-i", "0"]
            used, util = subprocess.run(query + ["--query-gpu=memory.used,utilization.gpu"], capture_output=True,
                                        text=True, timeout=30).stdout.strip().split(", ")
            apps = subprocess.run(query + ["--query-compute-apps=pid,used_memory"], capture_output=True,
                                  text=True, timeout=30).stdout.splitlines()
            own = sum(int(line.split(", ")[1]) for line in apps if int(line.split(", ")[0]) in pids)
            self.gpu_util.append(float(util))
            self.other_gpu_mib.append(float(used) - own)
        except (subprocess.SubprocessError, ValueError, IndexError, OSError):
            pass

    def run(self) -> None:
        last_gpu = 0.0
        while not self.stop_flag.wait(0.5):
            pids = self._sample_memory()
            if time.time() - last_gpu > 5.0:
                last_gpu = time.time()
                self._sample_gpu(pids)


def cpu_seconds() -> float:
    usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(item.ru_utime + item.ru_stime for item in usage)


def main() -> None:
    torch.set_num_threads(args.threads)
    config_dict = json.loads(args.config_file.read_text())
    config = json_args(config_dict, args.experiment, config_dir=args.config_file.resolve().parent)
    apply_single_value_hyperparams(config)
    config.output_dir = args.work_dir
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.preprocess_cache = True
    config.preprocess_cache_dir = args.cache_dir
    config.subset_max_cells = args.subset_cells
    if args.subset_cells:  # a smoke test has too few cells for the paper's cell-type filters
        config.min_cells_per_type = 20
        config.min_ref_cells_per_type = 1
    adata = load_and_prepare_data_cached(config)  # the cache key uses the base seed: same input for all runs

    method = args.method
    # Monitoring that training does not need is off for all CLEAR arms.
    config.conftr_diagnostics = False
    if method in ARMS:
        config.conftr_conformal = ARMS[method]
        config.conftr_fixed_epochs = args.fixed_epochs
        method = "conftr"
    config.seed = args.seed
    set_global_seeds(args.seed)

    sampler = Sampler()
    baseline_pss = proc_pss(os.getpid())
    sampler.start()
    gpu = torch.cuda.is_available()
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    load_before = os.getloadavg()[0]
    cpu_start, wall_start = cpu_seconds(), time.perf_counter()
    embedding = np.asarray(METHOD_REGISTRY[method](adata, config))
    if gpu:
        torch.cuda.synchronize()
    wall = time.perf_counter() - wall_start
    cpu = cpu_seconds() - cpu_start
    sampler.stop_flag.set()
    sampler.join()

    if embedding.shape[0] != adata.n_obs or not np.all(np.isfinite(embedding)):
        raise ValueError(f"Invalid embedding from {args.method}: {embedding.shape}")

    row = {
        "task": args.config_file.stem,
        "experiment": args.experiment,
        "method": args.method,
        "seed": args.seed,
        "n_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_batches": int(adata.obs[config.batch_key].nunique()),
        "threads": args.threads,
        "wall_seconds": wall,
        "cpu_seconds": cpu,
        "peak_pss_mib": sampler.peak_pss / 2**20,
        "baseline_pss_mib": baseline_pss / 2**20,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if gpu else 0.0,
        "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if gpu else 0.0,
        "gpu_util_mean": statistics.fmean(sampler.gpu_util) if sampler.gpu_util else None,
        "other_gpu_mib_mean": statistics.fmean(sampler.other_gpu_mib) if sampler.other_gpu_mib else None,
        "load_average_start": load_before,
    }
    history = getattr(config, "conftr_last_history", None)
    if history:
        warmup = int(config.epochs_CG_start) + 1
        seconds = [entry["train_seconds"] for entry in history]
        row.update(
            epochs=len(history),
            batch_size=config.conftr_last_batch_size,
            median_epoch_seconds_warmup=statistics.median(seconds[1:warmup]) if len(seconds) > 2 else None,
            median_epoch_seconds_conformal=statistics.median(seconds[warmup:]) if len(seconds) > warmup else None,
        )
    args.output_json.write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
