# Reproducing the paper experiments

This guide explains how to run the experiments of the CLEAR paper with the scripts in `paper/`, and how to rebuild the figures and tables with `plots/scripts/`. To use CLEAR on your own data, see the [README](../README.md).

---

## 1. Setup

**Working directory.** Run every command from the repository root.

**Environment.** The experiments use the `integration` environment of `pixi.toml` (Linux x86-64, CUDA 12.1). Install it once:

```bash
pixi install -e integration
alias crun='pixi run -e integration'
```

FastMNN runs in a separate R environment. Install it once too:

```bash
pixi install --manifest-path envs/fastmnn/pixi.toml
```

**Data.** The datasets are not included in the repository. The configs read them from `data/`:

| Config | File |
|---|---|
| `paper/mb-config.json` | `data/MB_processed.h5ad` |
| `paper/kidsney-config.json`, `paper/kidsney-config-hyperparams.json` | `data/diabetic-kidney-disease_processed.h5ad` |
| `paper/atac-config.json` | `data/atac_processed.h5ad` |
| `paper/gexV9-config.json` | `data/gexV9_processed.h5ad` |
| `paper/hypo-config.json` | `data/hypo_processed.h5ad` |
| `paper/immune-config.json` | `data/immune_processed.h5ad` |

Each file needs raw counts in `adata.layers["counts"]`, and the batch and cell-type columns that the config names in `adata.obs`. The runners select the highly variable genes and build the log-normalized layer themselves.

**Outputs.** Each experiment writes to `results/<dataset>/<experiment>/`. Create `logs/` for the log files: `mkdir -p logs`. The folders `data/`, `results/` and `logs/` are ignored by git.

---

## 2. Scripts

| Script | Purpose |
|---|---|
| `paper/run_experiments.py` | Integration benchmark: CLEAR (`conftr`) and the baselines scVI, scANVI, ComBat, Scanorama, Harmony and FastMNN. Integration metrics and conformal coverage. Also runs the hyperparameter sweeps. |
| `paper/_run_experiments_annotation.py` | Annotation protocol for CLEAR. |
| `paper/_run_annotation_baselines.py` | The same annotation protocol for the baselines. |
| `paper/run_all.py` | Launcher for all benchmark and annotation jobs of `paper/run_all_jobs.json`. |
| `paper/run_annotation_queue.py` | Launcher for the annotation tasks that keep calibration cells out of the integration (CLEAR and baselines). |
| `paper/run_performance.py` | Runtime and memory benchmark. Starts `paper/_performance_worker.py` once per measurement. |
| `paper/recompute_kbet.py` | Computes kBET per cell type on saved embeddings. Required before the figures. |

Options of the benchmark and annotation runners:

- `--dry-run`: print the plan (experiments, seeds, output folder) without loading data. The data file must exist. Use it first.
- `--resume`: reuse finished outputs after a crash or an interruption.
- `--overwrite`: delete the experiment output folder, then run. This is destructive.
- `--use-preprocess-cache`: reuse the preprocessed data when `preprocess_cache_dir` is set in the config.

Options of the benchmark runner only:

- `--metrics-neighbors-backend pynndescent`: kNN search on the CPU. All paper runs used it.
- `--skip-umap`, `--skip-metrics`, `--skip-full-h5ad`: skip parts of the output.

---

## 3. Integration benchmark

Each experiment runs 5 repetitions with seeds 42 to 46.

| Dataset | Config | Experiment |
|---|---|---|
| Multimodal brain (MB) | `paper/mb-config.json` | `experimento-batch-coverage` |
| Diabetic kidney disease (DKD) | `paper/kidsney-config.json` | `experimento-batch-coverage` |
| DKD | `paper/kidsney-config.json` | `experimento-assay-coverage` |
| ATAC | `paper/atac-config.json` | `experimento-batch-coverage` |
| Gene expression | `paper/gexV9-config.json` | `experimento-batch-coverage` |
| Gene expression | `paper/gexV9-config.json` | `experimento-development-coverage` |
| Hypothalamus | `paper/hypo-config.json` | `experimento-assay-coverage` |
| Immune | `paper/immune-config.json` | `experimento-batch-coverage` |
| Immune | `paper/immune-config.json` | `experimento-assay-coverage` |
| Immune | `paper/immune-config.json` | `experimento-development-coverage` |

Run one experiment (replace `CONFIG`, `EXP` and `NAME`):

```bash
crun python paper/run_experiments.py --config-file paper/CONFIG --experiment-name EXP --dry-run

nohup pixi run -e integration python paper/run_experiments.py \
  --config-file paper/CONFIG --experiment-name EXP \
  --metrics-neighbors-backend pynndescent \
  > logs/NAME.log 2>&1 &
```

Start with MB, the smallest dataset. On one GPU an experiment takes from about one hour (MB) to about one day (immune).

Experiments whose name ends in `-prueba`, and `experimento-tissue-coverage` in `gexV9-config.json`, are development tests. They are not part of the paper.

---

## 4. Hyperparameter sweeps

`paper/kidsney-config-hyperparams.json` holds five sweeps on DKD, with one repetition each: `pruebas-beta`, `pruebas-CG_start`, `pruebas-lambda`, `pruebas-gamma` and `pruebas-batch-size`. Each sweep crosses one hyperparameter with the final temperature T of the temperature schedule. Leave out `--experiment-name` to run all five:

```bash
nohup pixi run -e integration python paper/run_experiments.py \
  --config-file paper/kidsney-config-hyperparams.json \
  --metrics-neighbors-backend pynndescent \
  > logs/hyperparams_dkd.log 2>&1 &
```

The results go to `results/hyperparams/diabetic-kidney/experimento-pruebas-<param>/`.

---

## 5. Annotation experiments

The annotation protocol splits the cells of a task into these subsets:

| Subset | Share | Use |
|---|---|---|
| `ref_train` | 65 % of the reference | CLEAR integration (80 % training, 20 % validation); classifier of both schemes |
| `ref_cal` | 35 % of the reference | Calibration of the `simple` scheme |
| `target_fit` | 65 % of the known query cells | CLEAR integration; classifier of the `semi_supervised` scheme |
| `target_cal` | 35 % of the known query cells | Calibration of the `semi_supervised` scheme |
| `target_unknown` | 50 % of the query | Evaluation of both schemes |

With `exclude_calibration_from_integration: true`, CLEAR integrates only `ref_train` and `target_fit`. The cells that calibrate or that are evaluated never enter the integration, and the run stops if one of them does. The `experimento-*-annotation` experiments of the main configs keep the default (`false`).

**Configs.**

- `paper/{mb,kidsney,gexV9}-annotation-calheldout-config.json`: calibration cells held out, set rule `aps_mondrian`.
- `paper/{mb,kidsney,gexV9}-annotation-calheldout-setrules-config.json`: the same runs, scored with the four deterministic set rules.
- `paper/*-annotation-calheldout-randaps-config.json`: the same protocol, scored with all seven set rules. These configs also save the candidate score matrices (`save_candidate_scores: true`), so that other set rules can be scored later without training again. They include one task per scenario of the benchmark (DKD donor, gene expression age, ATAC study, hypothalamus assay, and immune donor, assay and age).

**Set rules** (`--set-methods`): `threshold`, `mondrian`, `aps` and `aps_mondrian` (the default) are deterministic. `aps_randomized`, `aps_mondrian_randomized` and `aps_mondrian_randomized_nonempty` are the randomized APS rules (Romano et al., 2020): their sets can be empty, except with `_nonempty`, which always keeps the most probable label.

**CLEAR:**

```bash
crun python paper/_run_experiments_annotation.py \
  --config-file paper/mb-annotation-calheldout-config.json \
  --experiment-name experimento-batch-annotation-calheldout
```

**Baselines.** `paper/_run_annotation_baselines.py` uses the same subsets, classifier, calibration and evaluation as CLEAR. Only the embedding changes. It needs a config with `exclude_calibration_from_integration: true`.

- scVI and scANVI learn only from `ref_train` and `target_fit`, then embed all the cells of the task. scANVI gets the labels of the cells it learns from, and no other labels.
- Harmony, Scanorama, FastMNN and ComBat cannot embed new cells, so they integrate all the cells of the task at once. They use the batch and never the cell type, so calibration and test cells enter the integration without a label.

```bash
crun python paper/_run_annotation_baselines.py \
  --config-file paper/mb-annotation-calheldout-config.json \
  --experiment-name experimento-batch-annotation-calheldout
```

The outputs go to the `output_dir` of the config (CLEAR) and to `<output_dir>-baselines/<method>/` (baselines).

**Queue launcher.** `paper/run_annotation_queue.py` runs the seven extra randomized-APS tasks, with one queue for CLEAR and one for the baselines. It starts a job when enough RAM and GPU memory stay free, restarts failed jobs with `--resume`, and checks the output files of each job. It uses the Python interpreter that starts it. Set `CLEAR_PYTHON` to use another one.

```bash
python3 paper/run_annotation_queue.py --dry-run
nohup pixi run -e integration python paper/run_annotation_queue.py > logs/annotation_queue.log 2>&1 &
python3 paper/run_annotation_queue.py --status
```

**Self-test.** A check of the annotation code on synthetic data, which takes a few seconds:

```bash
crun python paper/_run_experiments_annotation.py --smoke-test
```

---

## 6. Run everything with `paper/run_all.py`

The launcher runs the 18 jobs of `paper/run_all_jobs.json`: the benchmark, the hyperparameter sweeps and the CLEAR annotation runs of the main configs. It uses only the Python standard library, so plain `python3` is enough. Each job runs in the `integration` environment.

```bash
python3 paper/run_all.py --dry-run                         # jobs, commands, GPU state
nohup python3 paper/run_all.py > logs/run_all.log 2>&1 &   # run
python3 paper/run_all.py --status                          # progress
python3 paper/run_all.py --verify-only                     # check the outputs of every job
```

Stop it with `kill <pid>`: the running jobs stop too. Start it again to continue, because finished jobs are skipped. The state is saved in `logs/run_all_state.json`. Delete this file to start the job list from the beginning.

- **Start of a job.** A job starts only when the free GPU memory has stayed above its expected peak plus a margin for some minutes (`--default-peak-mib`, `--margin-mib`, `--admission-window`). At most two jobs run at the same time (`--max-parallel`).
- **End of a job.** The exit code is not enough, because a runner survives a failed method. A job is done only when its manifest shows that all runs and methods finished, the metrics table has all rows, and no `logreg_covgap` is NaN.
- **Failures.** A job that fails because of GPU memory waits and starts again with `--resume`. Any other failure moves the job to `review` and the queue continues. Fix the cause, then run `python3 paper/run_all.py --retry-review`.

To add a job, add a line to `paper/run_all_jobs.json`.

---

## 7. FastMNN

`fastmnn` calls the official `batchelor::fastMNN` through `paper/fastmnn_runner.R`, in the environment `envs/fastmnn`.

- **Input:** the log-normalized layer and the same highly variable genes as the other methods. FastMNN gets no cell-type labels and no reference batch.
- **Parameters:** `d=50`, `k=20`, `ndist=3`, `cos.norm=TRUE`, `auto.merge=FALSE` and the default merge order. To change them, set `fastmnn_d`, `fastmnn_k` or `fastmnn_ndist` in a config.
- **Diagnostics:** each repetition writes `fastmnn_diagnostics_seed<seed>/` with `merge_summary.csv` (pairs, batch size, skipped merges and lost variance of each merge step) and `session_info.txt`.
- **Resources:** it runs on the CPU.

---

## 8. Figures and tables

The figures read kBET from `kbet_per_label_summary.csv` in each experiment folder. Compute it first:

```bash
crun python paper/recompute_kbet.py results/MB/experimento-batch-coverage results/immune/experimento-batch-coverage ...
```

For the hyperparameter sweeps, which save no `.h5ad`, add `--obs-config paper/kidsney-config-hyperparams.json --obs-experiment <sweep>`.

Then build the figures:

```bash
cd plots/scripts
pixi run --manifest-path ../../pixi.toml -e integration python run_all.py
```

`run_all.py` builds the UMAP panel, the coverage-gap figures and the rank panels. The other scripts run on their own:

- `make_supplementary_tables.py`: the benchmark tables in LaTeX.
- `make_hyperparam_tables.py`: the hyperparameter tables in LaTeX.
- `plot_performance.py`: the runtime and memory figure (Section 9).

Figures go to `plots/results/` and LaTeX tables to `plots/latex/`. The order, labels and colors of the methods are set in `plots/scripts/_plotting_common.py`.

---

## 9. Runtime and memory benchmark

`paper/run_performance.py` measures all methods apart from the other experiments. Do not run it together with `paper/run_all.py`: it does not start while the launcher holds its lock.

```bash
# 1. Build the preprocessing cache outside the measurements.
crun python paper/_performance_worker.py \
  --config-file paper/immune-config.json --experiment experimento-batch-coverage --method combat --seed 42 \
  --output-json /tmp/warm.json --work-dir /tmp/warm --cache-dir results/performance/.preprocess_cache

# 2. Measurements: 8 methods x 3 repetitions.
METHODS="combat fastmnn harmony scanorama scanvi scvi conftr cvae_fixed_epochs"
python3 paper/run_performance.py --dry-run --tasks immune --reps 3 --fixed-epochs 350 --methods $METHODS
nohup python3 paper/run_performance.py --tasks immune --reps 3 --fixed-epochs 350 --methods $METHODS \
  > logs/run_performance.log 2>&1 &

# 3. Figure.
cd plots/scripts && pixi run --manifest-path ../../pixi.toml -e integration python plot_performance.py
```

**Design.**

- **Dataset:** immune, batch task, all cells, 3,000 genes.
- **Methods:** the seven methods plus `cvae_fixed_epochs`, which is the CLEAR model without the conformal loss (`conformal=False`). Pair it with `conftr` by seed to measure the cost of the conformal loss.
- **One process per measurement**, so each method gets its own memory peaks.
- **What the clock covers:** only the method call, including the method's own PCA. Data loading, preprocessing, metrics and UMAP are outside.
- **Same input:** all methods get the same preprocessed data and at most 16 CPU threads (`--threads`). Each method keeps its benchmark settings.
- **Order:** the method order is shuffled in each repetition.
- **Quiet GPU:** a measurement starts when GPU use stays low and enough memory is free (`--max-gpu-util`, `--min-free-mib`, `--quiet-seconds`). Each row records whether this condition was met.
- **CLEAR without monitoring:** CLEAR is timed without its per-epoch monitoring (logistic regression and plots), which training does not need.

Restarting skips finished measurements. Results go to `results/performance/raw.csv`.

| Column | Meaning |
|---|---|
| `wall_seconds` | Elapsed time |
| `cpu_seconds` | CPU time of the process tree |
| `peak_pss_mib` | Peak RAM of the process tree (PSS) |
| `baseline_pss_mib` | RAM before the method starts |
| `peak_gpu_allocated_mib` | Peak memory of PyTorch tensors on the GPU |
| `peak_gpu_reserved_mib` | Peak memory that PyTorch reserved from the driver |

---

## 10. Evaluation protocol

- **Seeds.** Repetition r uses seed 42 + r. The data splits depend only on this seed.
- **Training.** CLEAR trains for 350 fixed epochs (`conftr_fixed_epochs` in every main config). Its quantile uses a straight-through estimator: the exact empirical quantile in the forward pass and the gradient of the mean in the backward pass.
- **Test cells.** Half of the validation cells form a test set (`EVALUATION_TEST_FRACTION = 0.5`). CLEAR training never reads it. Coverage and set size are measured only on these cells, which are the same for all methods. The integration metrics use all cells.
- **Coverage gap.** A logistic regression is fitted on the embedding of the reference training cells and calibrated on held-out reference cells. `logreg_covgap` is the largest gap between target and empirical coverage over nine target coverages. With several reference batches, the tasks are combined with the same objective.
- **Labels absent from the reference.** A target cell whose label the classifier never saw counts as not covered. The coverage table reports these cells in `n_eval_unseen_label`. The filter `min_ref_cells_per_type` (10 in every config) removes, before integration and for all methods, the cell types with fewer than 10 cells in a reference batch.
- **kBET.** kBET follows the scIB definition: the acceptance rate per cell type (`scib_metrics.kbet_per_label`, 90 neighbours), averaged over cell types. Higher is better.
- **Records.** Each output folder gets `run_manifest.json` and `source_config.json`, with the command, the resolved config and the software versions. A runner exits with code 1 if a method failed or if a coverage value is missing.
