#!/usr/bin/env python3
"""Runtime and memory benchmark of all integration methods, one measurement at a time.

Run it apart from the experiments: timings taken next to other jobs are not comparable.

    python3 paper/run_performance.py --dry-run
    nohup python3 paper/run_performance.py > logs/run_performance.log 2>&1 &

It uses only the standard library. Finished measurements are skipped on restart, so `kill <pid>` and
launching again is safe. See the runtime and memory section of docs/RUN_EXPERIMENTS.md for the design.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import logging
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# One task per dataset, from small to large: real datasets give the size range.
TASKS = [
    ("mb-config.json", "experimento-batch-coverage"),
    ("kidsney-config.json", "experimento-batch-coverage"),
    ("atac-config.json", "experimento-batch-coverage"),
    ("gexV9-config.json", "experimento-batch-coverage"),
    ("immune-config.json", "experimento-batch-coverage"),
    ("hypo-config.json", "experimento-assay-coverage"),
]
METHODS = ["combat", "fastmnn", "harmony", "scanorama", "scanvi", "scvi", "conftr",
           "clear_fixed_epochs", "cvae_fixed_epochs"]
OOM_PATTERN = re.compile(r"out of memory|OutOfMemoryError", re.IGNORECASE)


def gpu_state() -> tuple[int, float]:
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
        capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    free, util = output.strip().split(", ")
    return int(free), float(util)


def wait_for_quiet_gpu(args: argparse.Namespace) -> bool:
    """Wait until other jobs leave the GPU mostly idle. Returns False if the wait ran out."""
    deadline = time.time() + args.max_wait_minutes * 60
    quiet_since = None
    while time.time() < deadline:
        try:
            free, util = gpu_state()
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            logging.warning("nvidia-smi failed: %s", exc)
            time.sleep(args.poll_seconds)
            continue
        if free >= args.min_free_mib and util <= args.max_gpu_util:
            quiet_since = quiet_since or time.time()
            if time.time() - quiet_since >= args.quiet_seconds:
                return True
        else:
            quiet_since = None
        time.sleep(args.poll_seconds)
    return False


def plan(args: argparse.Namespace) -> list[tuple[str, str, str, int]]:
    """All measurements. Method order is shuffled in each repetition, so a slow period hits no method on purpose."""
    tasks = [t for t in TASKS if not args.tasks or Path(t[0]).stem.split("-")[0] in args.tasks]
    methods = args.methods or METHODS
    jobs = []
    for rep in range(args.reps):
        for config, experiment in tasks:
            order = methods[:]
            random.Random(f"{config}{rep}").shuffle(order)
            jobs.extend((config, experiment, method, args.seed + rep) for method in order)
    return jobs


def done_keys(raw_path: Path) -> set[tuple[str, str, str]]:
    if not raw_path.exists():
        return set()
    with raw_path.open(newline="") as handle:
        return {(r["task"], r["method"], r["seed"]) for r in csv.DictReader(handle)}


def append_row(raw_path: Path, row: dict) -> None:
    rows = []
    if raw_path.exists():
        with raw_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    rows.append({k: "" if v is None else v for k, v in row.items()})
    columns = list(dict.fromkeys(key for r in rows for key in r))
    temp = raw_path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(raw_path)


def run_job(args, job, log_path: Path, result_path: Path) -> tuple[int, Path]:
    config, experiment, method, seed = job
    command = [
        "pixi", "run", "--manifest-path", str(args.pixi_manifest), "-e", "integration",
        "python", "paper/_performance_worker.py",
        "--config-file", f"paper/{config}", "--experiment", experiment, "--method", method, "--seed", str(seed),
        "--output-json", str(result_path), "--threads", str(args.threads), "--fixed-epochs", str(args.fixed_epochs),
        "--subset-cells", str(args.subset_cells), "--cache-dir", str(args.output_dir / ".preprocess_cache"),
    ]
    with tempfile.TemporaryDirectory(dir=args.output_dir, prefix=".work_") as work_dir, log_path.open("w") as log:
        process = subprocess.Popen(command + ["--work-dir", work_dir], cwd=ROOT, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        args.current = process
        code = process.wait()
        args.current = None
    return code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "performance")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=16, help="CPU threads allowed to every method.")
    parser.add_argument("--fixed-epochs", type=int, default=40, help="Epochs of the conformal-loss comparison.")
    parser.add_argument("--tasks", nargs="*", help="Dataset prefixes, for example: mb kidsney.")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--subset-cells", type=int, default=0, help="For smoke tests only.")
    parser.add_argument("--max-gpu-util", type=float, default=20.0, help="Start only under this GPU use (%%).")
    parser.add_argument("--min-free-mib", type=int, default=24000)
    parser.add_argument("--quiet-seconds", type=int, default=120, help="The GPU must stay quiet this long.")
    parser.add_argument("--max-wait-minutes", type=float, default=720, help="Then start anyway; the row is flagged.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-oom-retries", type=int, default=3)
    parser.add_argument("--pixi-manifest", type=Path, default=ROOT / "pixi.toml")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", stream=sys.stdout)
    args.output_dir = args.output_dir.resolve()
    raw_path = args.output_dir / "raw.csv"
    jobs = plan(args)
    if args.dry_run:
        done = done_keys(raw_path)
        for config, experiment, method, seed in jobs:
            mark = "done" if (Path(config).stem, method, str(seed)) in done else "todo"
            print(f"[{mark}] {config} {experiment} {method} seed={seed}")
        print(f"{len(jobs)} measurements")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(exist_ok=True)
    locks = []
    for lock_path in (args.output_dir / "run_performance.lock", ROOT / "logs" / "run_all.lock"):
        if not lock_path.parent.exists():
            continue
        lock = lock_path.open("w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"{lock_path.name} is held: another run is active. Timings would not be comparable.", file=sys.stderr)
            return 2
        locks.append(lock)

    args.current = None
    stopping = []

    def stop(*_):
        stopping.append(True)
        if args.current is not None:
            os.killpg(args.current.pid, signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    failed = []
    for job in jobs:
        config, experiment, method, seed = job
        task = Path(config).stem
        if (task, method, str(seed)) in done_keys(raw_path):
            continue
        for attempt in range(args.max_oom_retries + 1):
            if stopping:
                return 1
            quiet = wait_for_quiet_gpu(args)
            if stopping:
                return 1
            name = f"{task}__{method}__seed{seed}"
            log_path = log_dir / f"{name}.attempt{attempt}.log"
            result_path = args.output_dir / f".{name}.json"
            logging.info("START %s attempt %d (quiet GPU: %s)", name, attempt, quiet)
            code = run_job(args, job, log_path, result_path)
            if stopping:
                return 1
            if code == 0 and result_path.exists():
                row = json.loads(result_path.read_text())
                row["started_on_quiet_gpu"] = quiet
                append_row(raw_path, row)
                result_path.unlink()
                logging.info("DONE  %s %.1f s, %.0f MiB PSS", name, row["wall_seconds"], row["peak_pss_mib"])
                break
            if not OOM_PATTERN.search(log_path.read_text(errors="replace")):
                logging.error("FAILED %s (exit %d). See %s", name, code, log_path)
                failed.append(name)
                break
            logging.warning("OOM %s: waiting before retry", name)
            time.sleep(args.poll_seconds)
        else:
            failed.append(name)
    if failed:
        logging.error("%d measurement(s) failed: %s", len(failed), ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
