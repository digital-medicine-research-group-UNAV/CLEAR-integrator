#!/usr/bin/env python3
"""Run all CLEAR experiments on a shared GPU without losing work to an out-of-memory error.

The launcher starts a job only when enough GPU memory has stayed free, retries OOM failures
with --resume, and checks each job's outputs instead of trusting its exit code.

    python3 paper/run_all.py --dry-run       # show the jobs and the GPU state
    nohup python3 paper/run_all.py > logs/run_all.log 2>&1 &
    python3 paper/run_all.py --status        # progress of a run
    python3 paper/run_all.py --verify-only   # check the outputs of every job

It uses only the standard library. Stop it with `kill <pid>`: running jobs are stopped too,
and the next launch continues them with --resume. See docs/RUN_EXPERIMENTS.md.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import itertools
import json
import logging
import math
import os
import re
import signal
import subprocess
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
RUNNERS = {"benchmark": "paper/run_experiments.py", "annotation": "paper/_run_experiments_annotation.py"}
OOM_PATTERN = re.compile(r"out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED", re.IGNORECASE)
PENDING, RUNNING, DONE, REVIEW = "pending", "running", "done", "review"


@dataclass
class Job:
    runner: str
    config: str
    experiment: str
    status: str = PENDING
    attempts: int = 0
    oom_retries: int = 0
    not_before: float = 0.0  # earliest start time (epoch seconds), set by the OOM backoff
    peak_mib: int = 0        # largest GPU memory seen for this job, in any attempt
    resume: bool = False
    pgid: int = 0            # process group of the running attempt
    problems: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{Path(self.config).stem}__{self.experiment}"


def load_experiment(root: Path, job: Job) -> dict:
    """Merge default_params and the experiment block, as the runners do."""
    data = json.loads((root / "paper" / job.config).read_text())
    merged = dict(data.get("default_params", {}))
    merged.update(data[job.experiment])
    return merged


def expected_runs(params: dict) -> int:
    grid = params.get("hyperparams", {}).values()
    n_variants = math.prod(len(v) for v in grid) if grid else 1
    return n_variants * max(1, int(params.get("n_repetitions", 1)))


def verify_job(root: Path, job: Job) -> list[str]:
    """Return what is missing or wrong in a job's outputs. An empty list means complete."""
    params = load_experiment(root, job)
    output_dir = (root / "paper" / params["output_dir"]).resolve()
    n_runs = expected_runs(params)
    annotation = job.runner == "annotation"
    manifest_path = output_dir / ("annotation_run_manifest.json" if annotation else "run_manifest.json")
    table_name = "annotation_metrics" if annotation else "metrics"
    table_path = output_dir / f"{table_name}_all_repetitions_{job.experiment}.csv"

    if not manifest_path.exists():
        return [f"missing {manifest_path.name}"]
    try:
        runs = json.loads(manifest_path.read_text()).get("runs", {})
    except (json.JSONDecodeError, OSError) as exc:
        return [f"cannot read {manifest_path.name}: {exc}"]

    problems = []
    n_done = sum(state.get("status") == "done" for state in runs.values())
    if n_done < n_runs:
        problems.append(f"{n_done}/{n_runs} runs finished")
    for run_name, state in runs.items():
        if state.get("status") not in ("done", None):
            problems.append(f"{run_name}: {state.get('status')} {str(state.get('error', ''))[:200]}".rstrip())
        for method, method_state in state.get("methods", {}).items():
            if method_state.get("status") != "done":
                error = str(method_state.get("error", ""))[:200]
                problems.append(f"{run_name}/{method}: {method_state.get('status')} {error}".rstrip())

    if not table_path.exists():
        problems.append(f"missing {table_path.name}")
    elif not annotation:
        with table_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        methods = params.get("methods", [])
        if len(rows) != n_runs * len(methods):
            problems.append(f"{table_path.name}: {len(rows)} rows, expected {n_runs * len(methods)}")
        for row in rows:
            if row.get("logreg_covgap", "").strip().lower() in ("", "nan"):
                problems.append(f"{row.get('run_name')}/{row.get('method')}: logreg_covgap is NaN")
    return problems


def is_oom_failure(problems: list[str], log_path: Path) -> bool:
    """True only when memory explains every recorded failure, so a retry can help."""
    failures = [p for p in problems if ": failed" in p]
    if failures:
        return all(OOM_PATTERN.search(p) for p in failures)
    if any("logreg_covgap is NaN" in p for p in problems):
        return False
    try:
        return bool(OOM_PATTERN.search(log_path.read_text(errors="replace")))
    except OSError:
        return False


class Gpu:
    def __init__(self, index: int):
        self.index = str(index)

    def _query(self, what: str, kind: str = "gpu") -> list[list[str]]:
        output = subprocess.run(
            ["nvidia-smi", f"--query-{kind}={what}", "--format=csv,noheader,nounits", "-i", self.index],
            capture_output=True, text=True, check=True, timeout=60,
        ).stdout
        return [[c.strip() for c in line.split(",")] for line in output.splitlines() if line.strip()]

    def free_mib(self) -> int:
        return int(self._query("memory.free")[0][0])

    def used_by_pid(self) -> dict[int, int]:
        usage = {}
        for row in self._query("pid,used_memory", kind="compute-apps"):
            try:
                usage[int(row[0])] = int(row[1])
            except (ValueError, IndexError):  # the driver may report "[N/A]"
                pass
        return usage


def process_group(pid: int) -> Optional[int]:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except OSError:
        return False


class Launcher:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root = args.project_root.resolve()
        self.log_dir = self.root / "logs"
        self.state_path = self.log_dir / "run_all_state.json"
        self.gpu = Gpu(args.gpu)
        self.running: dict[str, subprocess.Popen] = {}
        self.free_history: deque = deque()
        self.stopping = False
        spec = json.loads((ROOT / "paper" / args.jobs).read_text())
        self.extra_args = {"benchmark": spec.get("benchmark_args", []), "annotation": spec.get("annotation_args", [])}
        self.jobs = self._load_state([Job(**job) for job in spec["jobs"]])

    def _load_state(self, jobs: list[Job]) -> list[Job]:
        if self.state_path.exists():
            saved = {j["runner"] + "/" + j["config"] + "/" + j["experiment"]: j
                     for j in json.loads(self.state_path.read_text())["jobs"]}
            for job in jobs:
                previous = saved.get(f"{job.runner}/{job.config}/{job.experiment}")
                if previous:
                    job.__dict__.update({k: previous[k] for k in Job.__dataclass_fields__ if k in previous})
        return jobs

    def save_state(self) -> None:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        temp = self.state_path.with_suffix(".tmp")
        temp.write_text(json.dumps({"updated": time.strftime("%F %T"), "jobs": [asdict(j) for j in self.jobs]}, indent=2))
        temp.replace(self.state_path)

    def command(self, job: Job) -> list[str]:
        command = [
            "pixi", "run", "--manifest-path", str(self.args.pixi_manifest), "-e", self.args.pixi_env,
            "python", RUNNERS[job.runner], "--config-file", f"paper/{job.config}", "--experiment-name", job.experiment,
            *self.extra_args[job.runner],
        ]
        return command + ["--resume"] if job.resume else command

    def required_mib(self, job: Job) -> int:
        """Largest memory this job is expected to use, from its own history or from any finished job."""
        if job.peak_mib:
            return job.peak_mib
        return max([self.args.default_peak_mib] + [j.peak_mib for j in self.jobs if j.status == DONE])

    def sample_gpu(self) -> None:
        now = time.time()
        self.free_history.append((now, self.gpu.free_mib()))
        # Keep one reading older than the window, so a full window is always measurable.
        while len(self.free_history) > 1 and now - self.free_history[1][0] >= self.args.admission_window:
            self.free_history.popleft()
        usage = self.gpu.used_by_pid()
        for job in self.jobs:
            if job.key in self.running:
                pgid = self.running[job.key].pid
                current = sum(mib for pid, mib in usage.items() if process_group(pid) == pgid)
                job.peak_mib = max(job.peak_mib, current)

    def can_admit(self, job: Job) -> bool:
        """Free memory must have stayed high for the whole window, a single reading proves little."""
        if self.free_history[-1][0] - self.free_history[0][0] < self.args.admission_window:
            return False
        lowest_free = min(free for _, free in self.free_history)
        usage = self.gpu.used_by_pid()
        # Running jobs may still grow up to their expected peak, so keep that memory for them.
        reserved = 0
        for other in self.jobs:
            if other.key in self.running:
                pgid = self.running[other.key].pid
                current = sum(mib for pid, mib in usage.items() if process_group(pid) == pgid)
                reserved += max(0, self.required_mib(other) - current)
        return lowest_free - reserved >= self.required_mib(job) + self.args.margin_mib

    def start(self, job: Job) -> None:
        job.attempts += 1
        job.status = RUNNING
        log_path = self.log_dir / f"{job.key}.attempt{job.attempts}.log"
        logging.info("START %s attempt %d (expected peak %d MiB) -> %s",
                     job.key, job.attempts, self.required_mib(job), log_path.name)
        with log_path.open("w") as handle:
            # A new session makes the job its own process group: it lets us attribute GPU memory and stop it.
            self.running[job.key] = subprocess.Popen(
                self.command(job), cwd=self.root, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True,
            )
        job.pgid = self.running[job.key].pid
        self.free_history.clear()  # the new job changes free memory, so the next admission needs a new window
        self.save_state()

    def finish(self, job: Job, return_code: int) -> None:
        del self.running[job.key]
        log_path = self.log_dir / f"{job.key}.attempt{job.attempts}.log"
        job.problems = verify_job(self.root, job)
        if return_code == 0 and not job.problems:
            job.status = DONE
            logging.info("DONE  %s (peak %d MiB, attempt %d)", job.key, job.peak_mib, job.attempts)
        elif is_oom_failure(job.problems, log_path) and job.oom_retries < self.args.max_oom_retries:
            delay = self.args.backoff_seconds * 2 ** job.oom_retries
            job.oom_retries += 1
            job.status, job.resume, job.not_before = PENDING, True, time.time() + delay
            logging.warning("OOM   %s: retry %d/%d in %d min", job.key, job.oom_retries, self.args.max_oom_retries, delay // 60)
        else:
            job.status = REVIEW
            logging.error("REVIEW %s (exit %d). Check %s\n  %s", job.key, return_code, log_path.name,
                          "\n  ".join(job.problems[:10]) or "no output problems recorded")
        self.save_state()

    def stop_children(self, *_) -> None:
        self.stopping = True
        logging.warning("Stopping: terminating %d running job(s). The next launch resumes them.", len(self.running))
        for process in self.running.values():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except OSError:
                pass

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop_children)
        signal.signal(signal.SIGINT, self.stop_children)
        self.save_state()
        while not self.stopping:
            for key, process in list(self.running.items()):
                code = process.poll()
                if code is not None:
                    self.finish(next(j for j in self.jobs if j.key == key), code)
            try:
                self.sample_gpu()
            except (subprocess.SubprocessError, ValueError, IndexError, OSError) as exc:
                logging.warning("nvidia-smi failed: %s", exc)
                time.sleep(self.args.poll_seconds)
                continue
            waiting = [j for j in self.jobs if j.status == PENDING]
            if not waiting and not self.running:
                break
            if len(self.running) < self.args.max_parallel:
                for job in waiting:
                    if time.time() >= job.not_before and self.can_admit(job):
                        self.start(job)
                        break
            self.save_state()
            time.sleep(self.args.poll_seconds)

        for process in self.running.values():  # only reached when stopping
            process.wait()
        time.sleep(self.args.stop_grace_seconds)
        for process in self.running.values():  # pixi exits first: remove anything that ignored SIGTERM
            if group_alive(process.pid):
                os.killpg(process.pid, signal.SIGKILL)
        for job in self.jobs:
            if job.key in self.running:
                job.status, job.resume = PENDING, True
        self.save_state()
        self.print_status()
        return 0 if all(j.status == DONE for j in self.jobs) else 1

    def print_status(self) -> None:
        for job in self.jobs:
            print(f"{job.status:8} attempts={job.attempts} oom_retries={job.oom_retries} "
                  f"peak={job.peak_mib:>6} MiB  {job.key} [{job.runner}]")
            for problem in job.problems[:5] if job.status != DONE else []:
                print(f"           {problem}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", default="run_all_jobs.json", help="Job list inside paper/.")
    parser.add_argument("--max-parallel", type=int, default=2, help="Jobs at the same time. Use 1 for strict series.")
    parser.add_argument("--default-peak-mib", type=int, default=16000, help="Expected peak of a job never measured.")
    parser.add_argument("--margin-mib", type=int, default=8000, help="Free memory kept above the expected peak.")
    parser.add_argument("--admission-window", type=int, default=300, help="Seconds free memory must stay high.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-oom-retries", type=int, default=5)
    parser.add_argument("--backoff-seconds", type=int, default=600, help="First OOM wait; it doubles on each retry.")
    parser.add_argument("--stop-grace-seconds", type=int, default=10, help="Wait before SIGKILL when stopping.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--pixi-env", default="integration")
    parser.add_argument("--pixi-manifest", type=Path, default=ROOT / "pixi.toml")
    parser.add_argument("--project-root", type=Path, default=ROOT, help="Folder with paper/ and results/.")
    parser.add_argument("--retry-review", action="store_true", help="Queue jobs in review again, with --resume.")
    parser.add_argument("--dry-run", action="store_true", help="Show jobs, commands and the GPU state, then exit.")
    parser.add_argument("--status", action="store_true", help="Show the saved progress, then exit.")
    parser.add_argument("--verify-only", action="store_true", help="Check the outputs of all jobs, then exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", stream=sys.stdout)
    launcher = Launcher(args)

    if args.status:
        launcher.print_status()
        return 0
    if args.verify_only:
        n_bad = 0
        for job in launcher.jobs:
            problems = verify_job(launcher.root, job)
            n_bad += bool(problems)
            print(f"{'OK     ' if not problems else 'PROBLEM'} {job.key} [{job.runner}]")
            for problem in problems[:10]:
                print(f"        {problem}")
        print(f"{len(launcher.jobs) - n_bad}/{len(launcher.jobs)} jobs complete")
        return 1 if n_bad else 0
    if args.dry_run:
        print(f"GPU {args.gpu}: {launcher.gpu.free_mib()} MiB free. Max parallel: {args.max_parallel}.")
        for job in launcher.jobs:
            params = load_experiment(launcher.root, job)
            print(f"[{job.status}] {job.key}: {expected_runs(params)} runs, needs {launcher.required_mib(job) + args.margin_mib} MiB free")
            print("    " + " ".join(launcher.command(job)))
        return 0

    launcher.log_dir.mkdir(parents=True, exist_ok=True)
    lock = (launcher.log_dir / "run_all.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another run_all.py is already running in this folder.", file=sys.stderr)
        return 2
    for job in launcher.jobs:
        if job.status == RUNNING:  # the previous launcher died mid-job
            if job.pgid and group_alive(job.pgid):
                print(f"{job.key} is still running (process group {job.pgid}). Two runs would corrupt its "
                      f"output folder. Stop it with `kill -- -{job.pgid}`, then launch again.", file=sys.stderr)
                return 2
            job.status, job.resume = PENDING, True
        elif args.retry_review and job.status == REVIEW:
            job.status, job.resume, job.problems = PENDING, True, []
    return launcher.run()


if __name__ == "__main__":
    sys.exit(main())
