#!/usr/bin/env python3
"""Run the extra annotation tasks (CLEAR and the baselines) without losing work to a crash.

Two queues run at the same time: one for CLEAR (`_run_experiments_annotation.py`) and one for the
baselines (`_run_annotation_baselines.py`). Each queue runs the tasks in order, one at a time.

For each job the launcher:
1. waits until enough RAM and GPU memory stay free for `--admission-seconds`;
2. starts the runner with `--resume` in its own process group, with a high OOM score, so that if the
   server runs out of RAM the kernel stops this job before the jobs of other users;
3. checks the output files when the runner stops. If the exit code is not 0 or files are missing, it
   waits (10 min, doubled on each retry) and starts the job again with `--resume`, which skips the
   seeds that are complete. After `--max-attempts` failures the job goes to "review" and the queue
   continues with the next task.

Launching it again is safe: complete jobs are detected from their files and skipped.

    python3 paper/run_annotation_queue.py --dry-run
    setsid nohup python3 paper/run_annotation_queue.py > logs/annotation_extra_queue.log 2>&1 < /dev/null &
    python3 paper/run_annotation_queue.py --status

Stop it with `kill <launcher pid>`: running jobs are stopped too, and the next launch resumes them.
Standard library only.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Interpreter of the runners: the one that starts this launcher, unless CLEAR_PYTHON names another environment.
PY = os.environ.get("CLEAR_PYTHON", sys.executable)
RUNNERS = {"clear": "paper/_run_experiments_annotation.py", "baselines": "paper/_run_annotation_baselines.py"}
BASELINES = ("scvi", "scanvi", "harmony", "scanorama", "fastmnn", "combat")
SCHEMES = ("simple", "semi_supervised")
SEEDS = (42, 43, 44, 45, 46)
STATE = ROOT / "logs" / "annotation_extra_queue_state.json"
LOCK = ROOT / "logs" / "annotation_extra_queue.lock"

# (config file in paper/, experiment, size class). Order = order of execution in each queue.
TASKS = [
    ("kidsney-batch-annotation-calheldout-randaps-config.json", "experimento-batch-annotation-calheldout", "small"),
    ("atac-annotation-calheldout-randaps-config.json", "experimento-batch-annotation-calheldout", "medium"),
    ("gexV9-development-annotation-calheldout-randaps-config.json", "experimento-development-annotation-calheldout", "medium"),
    ("hypo-annotation-calheldout-randaps-config.json", "experimento-assay-annotation-calheldout", "large"),
    ("immune-annotation-calheldout-randaps-config.json", "experimento-batch-annotation-calheldout", "large"),
    ("immune-annotation-calheldout-randaps-config.json", "experimento-assay-annotation-calheldout", "large"),
    ("immune-annotation-calheldout-randaps-config.json", "experimento-development-annotation-calheldout", "large"),
]
# Free memory required before a job starts: (RAM GiB, GPU MiB). GPU values: benchmark peaks + margin.
NEEDS = {"small": (15, 6000), "medium": (45, 14000), "large": (90, 22000)}


def job_key(queue: str, config: str, experiment: str) -> str:
    return f"{queue}:{config.replace('-annotation-calheldout-randaps-config.json', '')}:{experiment}"


def output_dir(config: str, experiment: str) -> Path:
    spec = json.loads((ROOT / "paper" / config).read_text())[experiment]
    return (ROOT / "paper" / spec["output_dir"]).resolve()


def expected_files(queue: str, config: str, experiment: str) -> list[Path]:
    spec = json.loads((ROOT / "paper" / config).read_text())[experiment]
    rules = spec["set_methods"]
    out = output_dir(config, experiment)
    files = []
    for rep, seed in enumerate(SEEDS):
        prefix = f"{experiment}_rep{rep}_seed{seed}_"
        if queue == "clear":
            folders = [(out, None)]
        else:
            folders = [(out.parent / f"{out.name}-baselines" / m, m) for m in BASELINES]
        for folder, method in folders:
            if method:
                files.append(folder / f"{prefix}{method}_embedding.npy")
            for scheme in SCHEMES:
                for rule in rules:
                    files.append(folder / f"{prefix}annotation_metrics_{scheme}_{rule}.csv")
                    files.append(folder / f"{prefix}annotation_predictions_{scheme}_{rule}.csv")
    return files


def missing_files(job: dict) -> int:
    return sum(not p.exists() for p in expected_files(job["queue"], job["config"], job["experiment"]))


def ram_free_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024 ** 2
    return 0.0


def gpu_free_mib(gpu: int) -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def high_oom_score() -> None:
    """Runs in the child before exec: own process group, and the kernel picks it first under OOM."""
    os.setsid()
    try:
        Path("/proc/self/oom_score_adj").write_text("500")
    except OSError:
        pass


class Queue:
    def __init__(self, args):
        self.args = args
        saved = json.loads(STATE.read_text())["jobs"] if STATE.exists() else {}
        self.jobs = []
        self.alive: list[tuple[str, int]] = []
        for queue in ("clear", "baselines"):
            for config, experiment, size in TASKS:
                key = job_key(queue, config, experiment)
                job = {"key": key, "queue": queue, "config": config, "experiment": experiment, "size": size,
                       "status": "pending", "attempts": 0, "not_before": 0.0, "pgid": 0, "started": "", "ended": ""}
                job.update({k: v for k, v in saved.get(key, {}).items() if k in ("status", "attempts", "started", "ended")})
                if job["status"] == "running":
                    pgid = int(saved[key].get("pgid", 0))
                    if pgid and group_alive(pgid):  # a launch must refuse this; --status only reports it
                        self.alive.append((key, pgid))
                    else:  # previous launcher died; the files decide in run()
                        job["status"] = "pending"
                self.jobs.append(job)
        self.procs: dict[str, subprocess.Popen] = {}
        self.admit_since: dict[str, float] = {}

    def save(self) -> None:
        tmp = STATE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"updated": time.strftime("%F %T"), "jobs": {j["key"]: j for j in self.jobs}}, indent=1))
        tmp.replace(STATE)

    def start(self, job: dict) -> None:
        job["attempts"] += 1
        log = ROOT / "logs" / f"annotation_extra__{job['key'].replace(':', '__')}.attempt{job['attempts']}.log"
        cmd = [PY, RUNNERS[job["queue"]], "--config-file", f"paper/{job['config']}",
               "--experiment-name", job["experiment"], "--resume"]
        with log.open("w") as fh:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    preexec_fn=high_oom_score)
        self.procs[job["key"]] = proc
        job.update(status="running", pgid=proc.pid, started=time.strftime("%F %T"), ended="")
        logging.info("START %s attempt %d (RAM free %.0f GiB, GPU free %d MiB) -> %s",
                     job["key"], job["attempts"], ram_free_gib(), gpu_free_mib(self.args.gpu), log.name)
        self.save()

    def finish(self, job: dict, code: int) -> None:
        del self.procs[job["key"]]
        n_missing = missing_files(job)
        job["ended"] = time.strftime("%F %T")
        if code == 0 and n_missing == 0:
            job["status"] = "done"
            logging.info("DONE  %s (attempt %d)", job["key"], job["attempts"])
        elif job["attempts"] < self.args.max_attempts:
            delay = self.args.backoff_seconds * 2 ** (job["attempts"] - 1)
            job.update(status="pending", not_before=time.time() + delay)
            logging.warning("FAIL  %s exit=%s missing=%d: retry with --resume in %d min",
                            job["key"], code, n_missing, delay // 60)
        else:
            job["status"] = "review"
            logging.error("REVIEW %s exit=%s missing=%d after %d attempts; the queue continues",
                          job["key"], code, n_missing, job["attempts"])
        self.save()

    def admissible(self, job: dict) -> bool:
        ram, gpu = NEEDS[job["size"]]
        ok = ram_free_gib() >= ram and gpu_free_mib(self.args.gpu) >= gpu
        if not ok:
            self.admit_since.pop(job["queue"], None)
            return False
        first = self.admit_since.setdefault(job["queue"], time.time())
        return time.time() - first >= self.args.admission_seconds

    def stop_all(self, *_):
        for key, proc in list(self.procs.items()):
            logging.warning("STOP  %s (process group %d)", key, proc.pid)
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        time.sleep(10)
        for proc in self.procs.values():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for job in self.jobs:
            if job["status"] == "running":
                job["status"] = "pending"
        self.save()
        sys.exit(1)

    def run(self) -> int:
        signal.signal(signal.SIGTERM, self.stop_all)
        signal.signal(signal.SIGINT, self.stop_all)
        for job in self.jobs:  # complete outputs win over the saved state
            if job["status"] != "done" and missing_files(job) == 0:
                job["status"] = "done"
                logging.info("SKIP  %s: all output files present", job["key"])
        self.save()
        while True:
            for key, proc in list(self.procs.items()):
                code = proc.poll()
                if code is not None:
                    self.finish(next(j for j in self.jobs if j["key"] == key), code)
            for queue in ("clear", "baselines"):
                if any(j["queue"] == queue and j["status"] == "running" for j in self.jobs):
                    continue
                todo = [j for j in self.jobs if j["queue"] == queue and j["status"] == "pending"]
                if todo and time.time() >= todo[0]["not_before"] and self.admissible(todo[0]):
                    self.admit_since.pop(queue, None)
                    self.start(todo[0])
            if all(j["status"] in ("done", "review") for j in self.jobs):
                n_review = sum(j["status"] == "review" for j in self.jobs)
                logging.info("ALL DONE: %d done, %d review", len(self.jobs) - n_review, n_review)
                return 1 if n_review else 0
            time.sleep(self.args.poll_seconds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--admission-seconds", type=int, default=120, help="Time free memory must stay high.")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=6, help="First attempt + 5 retries.")
    parser.add_argument("--backoff-seconds", type=int, default=600, help="First wait after a failure; doubles.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", stream=sys.stdout)
    queue = Queue(args)
    if args.status or args.dry_run:
        print(f"RAM free {ram_free_gib():.0f} GiB | GPU {args.gpu} free {gpu_free_mib(args.gpu)} MiB")
        for job in queue.jobs:
            n_exp = len(expected_files(job["queue"], job["config"], job["experiment"]))
            print(f"{job['status']:8} attempts={job['attempts']} missing={missing_files(job):4}/{n_exp:<4} "
                  f"needs RAM {NEEDS[job['size']][0]} GiB, GPU {NEEDS[job['size']][1]} MiB  {job['key']}")
            if args.dry_run:
                print(f"         {PY} {RUNNERS[job['queue']]} --config-file paper/{job['config']} "
                      f"--experiment-name {job['experiment']} --resume")
        return 0
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock = LOCK.open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another run_annotation_queue.py is already running.", file=sys.stderr)
        return 2
    for key, pgid in queue.alive:
        print(f"{key} is still running (process group {pgid}). Two runs would write the same folder. "
              f"Stop it with `kill -- -{pgid}`, then launch again.", file=sys.stderr)
    if queue.alive:
        return 2
    return queue.run()


if __name__ == "__main__":
    sys.exit(main())
