# CLEAR Integration

CLEAR is a supervised batch-integration method for single-cell data. It trains a conditional variational autoencoder (cVAE) with a conformal training objective. The model aligns query batches to one or more reference batches with the cell-type labels, and it keeps the label structure usable for conformal prediction.

This repository contains:

- the `clear_integration` Python package, to integrate your own AnnData objects;
- a configurable benchmark runner, which compares CLEAR with scVI, scANVI, ComBat, Scanorama, Harmony and FastMNN on integration metrics and conformal coverage;
- the configs and scripts that reproduce the experiments of the paper (see [docs/RUN_EXPERIMENTS.md](docs/RUN_EXPERIMENTS.md)).

## Installation

CLEAR needs Python 3.10 or later. A CUDA GPU is recommended: training on the CPU works but is slow.

**With pip.** Clone the repository, then install the package and its dependencies from the repository root:

```bash
git clone https://github.com/digital-medicine-research-group-UNAV/CLEAR-integrator.git
cd CLEAR-integrator
pip install -e .
```

**With pixi (the environment of the paper).** `pixi.toml` and `pixi.lock` pin the exact environment used for the paper (Linux x86-64, CUDA 12.1):

```bash
pixi install -e integration
pixi run -e integration python paper/run_experiments.py --help
```

The scripts in `paper/` find the package in `src/` themselves, so they need no `pip install` inside the pixi environment.

**FastMNN (optional).** The `fastmnn` baseline runs the official R package `batchelor` in its own environment:

```bash
pixi install --manifest-path envs/fastmnn/pixi.toml
```

**torchsort (optional).** CLEAR training does not use torchsort. Without it, importing the package prints a `RuntimeWarning` that you can ignore.

## Quick start

### Input data

CLEAR needs an AnnData object with:

- raw counts, in a layer (for example `adata.layers["counts"]`);
- a batch column in `adata.obs`;
- a cell-type column in `adata.obs`, with a label for **every** cell, because the encoder takes the cell type as input;
- a **reference dictionary**, which maps each reference batch to the batches that CLEAR aligns with it (the list can include the reference itself).

### Preprocessing

The benchmark runner uses the following preprocessing. It selects highly variable genes on the counts, then log-normalizes them into the layer `lognorm_gaussian`, which CLEAR reads:

```python
import numpy as np
import scanpy as sc

adata = sc.read_h5ad("path/to/data.h5ad")

sc.pp.highly_variable_genes(
    adata, n_top_genes=3000, flavor="seurat_v3", batch_key="batch", layer="counts", subset=True
)
lognorm = sc.AnnData(X=adata.layers["counts"].astype(np.float32))
sc.pp.normalize_total(lognorm, target_sum=1e4)
sc.pp.log1p(lognorm)
adata.layers["lognorm_gaussian"] = lognorm.X
```

### Training and embedding

```python
from clear_integration import CLEARIntegrationModel

model = CLEARIntegrationModel(
    adata,
    batch_key="batch",
    cell_type_col="cell_type",
    layer="lognorm_gaussian",
    reference_dictionary={"donor_1": ["donor_1", "donor_2", "donor_3"]},
    seed=42,
    epochs=350,
    early_stopping=False,
    batch_size=1024,
    calibration_fraction=0.35,
)
model.train(
    beta=1.5,
    epochs_CG_start=15,
    conf_T_init=1.25,
    conf_T_max_decay=0.01,
    lambda_size=0.75,
    gamma_tau_align=1.5,
    verbose=1,
)

adata.obsm["X_clear"] = model.get_latent_representation()
model.save("results/clear_model.pt")
```

These settings are the ones of the paper for the diabetic kidney disease (DKD) dataset. The values for the other datasets are in `paper/*-config.json`. `CLEARIntegrationModel.load(path)` restores the trained network as `model.module`.

**Model options** (keyword arguments of `CLEARIntegrationModel`):

| Option | Default | Meaning |
|---|---|---|
| `epochs` | 3000 | Maximum number of training epochs. The paper trains for 350 epochs with `early_stopping=False`. |
| `early_stopping` | `True` | Stop when the validation monitors stop improving, once the temperature schedule has finished. |
| `val_loss_patience` | `None` | Alternative stopping rule: stop when the validation loss at the final temperature has not improved for this number of epochs. |
| `batch_size` | 64 | Initial mini-batch size. It is doubled until a mini-batch holds more than 90 reference cells on average. |
| `lr` | 5e-4 | Learning rate. |
| `calibration_fraction` | 0.3 | Fraction of the reference cells held out for conformal calibration. |
| `val_fraction` | 0.2 | Fraction of the remaining cells used for validation. |
| `conformal` | `True` | `False` trains the plain cVAE without the conformal objective. |
| `diagnostics` | `True` | Per-epoch monitoring (logistic regression on the latent space and training plots). Training does not need it. |
| `verbose` | 0 | 0 (silent), 1 or 2. |

**Training hyperparameters** (arguments of `train()`):

| Argument | Default | Meaning |
|---|---|---|
| `beta` | 1.0 | Weight of the KL term of the cVAE. |
| `epochs_CG_start` | 20 | Epoch at which conformal training starts. |
| `conf_T_init` | 1.5 | Initial temperature of the conformal objective. |
| `conf_T_max_decay` | 0.5 | Final temperature of the staircase temperature schedule. |
| `lambda_size` | 1.0 | Weight of the prediction-set size penalty. |
| `gamma_tau_align` | 1.5 | Weight of the alignment of the class thresholds across batches. |

## Running experiments with a config file

The benchmark runner integrates a dataset with CLEAR and the baselines, and computes integration metrics and conformal coverage. You describe each experiment in a JSON config.

### Entry points

```bash
python paper/run_experiments.py --config-file paper/immune-config.json --experiment-name experimento-batch-coverage
```

After `pip install -e .`, the same runner is also available as a command:

```bash
clear-run-experiments --config-file paper/immune-config.json --experiment-name experimento-batch-coverage
```

`run_experiments.py` at the repository root is a compatibility wrapper of the same runner.

### CLI options

`--config-file PATH`:
Required. JSON file with `default_params` and one or more named experiments. Relative paths in the JSON, such as `data_path` and `output_dir`, are relative to the folder of the JSON file.

`--experiment-name NAME`:
Experiment to run. If you leave it out, the runner runs every experiment of the file.

`--dry-run`:
Prints the plan (experiments, repetitions, seeds and hyperparameter variants) without loading data or training models. The config is still validated, so the data file must exist. Use it first.

`--resume`:
Reuses the saved outputs of finished methods. Use it after an interrupted run, or after a failure in the metrics or the UMAPs.

`--overwrite`:
Deletes the output folder of the experiment before the run. This is destructive.

`--use-preprocess-cache`:
Reuses the cached preprocessed data when `preprocess_cache_dir` is set in the config.

`--skip-umap`, `--skip-metrics`, `--skip-full-h5ad`:
Skip the UMAPs, the metrics, or the export of the `.h5ad` with all embeddings. The `.npy` embeddings are always saved.

`--metrics-neighbors-backend {jax,pynndescent}`:
Nearest-neighbour backend of the scIB metrics. `jax` is the default and is usually faster, but it can run out of GPU memory on large datasets. `pynndescent` runs on the CPU. It changes only the kNN-based metrics, not the training or the embeddings. All paper runs used `pynndescent`.

A run that finishes with a failed method or a missing coverage value lists the problems and exits with code 1.

### Common launch patterns

Check the plan:

```bash
python paper/run_experiments.py --config-file my-config.json --experiment-name my-experiment --dry-run
```

Run and keep the run alive after you close the terminal:

```bash
mkdir -p logs
nohup python paper/run_experiments.py --config-file my-config.json --experiment-name my-experiment \
  --metrics-neighbors-backend pynndescent > logs/my-experiment.log 2>&1 &
```

Resume after an interruption:

```bash
python paper/run_experiments.py --config-file my-config.json --experiment-name my-experiment --resume
```

Run all experiments of a config:

```bash
python paper/run_experiments.py --config-file my-config.json
```

### JSON configuration

A config has a `default_params` block and one block per experiment. The runtime config is built as:

```text
default_params + experiment block + CLI options
```

A minimal config for your own data:

```json
{
  "default_params": {
    "data_path": "data/my_data.h5ad",
    "seed": 42,
    "n_repetitions": 5,
    "n_top_genes": 3000,
    "min_cells_per_type": 300,
    "min_ref_cells_per_type": 10,
    "conftr_fixed_epochs": 350,
    "hyperparams": {
      "beta": [1.5],
      "epochs_CG_start": [15],
      "conf_T_init": [1.25],
      "conf_T_max_decay": [0.01],
      "lambda_size": [0.75],
      "gamma_tau_align": [1.5],
      "batch_size": [1024]
    }
  },
  "my-experiment": {
    "output_dir": "results/my-experiment",
    "batch_key": "batch",
    "cell_type_col": "cell_type",
    "methods": ["conftr", "scvi", "scanvi", "harmony", "scanorama", "combat"],
    "reference_dictionary": {"donor_1": ["donor_1", "donor_2", "donor_3"]}
  }
}
```

**Data and experiment:**

`data_path`: input `.h5ad` file.

`output_dir`: folder for embeddings, metrics, manifests, UMAPs and training plots.

`batch_key`: column of `adata.obs` with the batches.

`cell_type_col`: column of `adata.obs` with the cell-type labels.

`methods`: methods to run: `conftr` (CLEAR), `scvi`, `scanvi`, `combat`, `scanorama`, `harmony` and `fastmnn`. `fastmnn` needs the R environment (see Installation).

`reference_dictionary`: map from each reference batch to the batches that CLEAR aligns with it. The reference batches also define the conformal evaluation: a classifier fitted on reference cells is evaluated on the other batches.

**CLEAR hyperparameters** (`hyperparams`): `beta`, `epochs_CG_start`, `conf_T_init`, `conf_T_max_decay`, `lambda_size`, `gamma_tau_align` and `batch_size` (see the table above). Each value is a list. A list with one value is applied directly. Lists with several values create a grid (Cartesian product), and each variant gets its own outputs.

**CLEAR training:**

`conftr_fixed_epochs`: train CLEAR for this number of epochs, without early stopping (350 in the paper).

`conftr_val_loss_patience`: stop CLEAR when the validation loss at the final temperature has not improved for this number of epochs.

`conftr_batch_size`: CLEAR batch size, if it must differ from `batch_size`.

**Data filters and preprocessing:**

`subset_max_cells`: maximum number of cells after loading; `0` keeps all cells.

`seed` and `n_repetitions`: repetition r uses seed `seed + r`. The data splits depend only on this seed.

`min_cells_per_type`: removes cell types with fewer cells than this, counted over all batches.

`min_ref_cells_per_type`: removes cell types with fewer cells than this in any reference batch (default 10; `0` disables the filter).

`n_top_genes`: number of highly variable genes.

`counts_layer` (default `counts`) and `lognorm_layer` (default `lognorm_gaussian`): layer with the raw counts, and the log-normalized layer that the runner creates.

**Baselines:**

`scvi_latent_dim`, `scvi_max_epochs`, `scvi_batch_size` and `scvi_gene_likelihood` configure scVI.

`scanvi_latent_dim`, `scanvi_max_epochs`, `scanvi_batch_size`, `scanvi_unlabeled_fraction` and `scanvi_unlabeled_category` configure scANVI.

`fastmnn_d`, `fastmnn_k` and `fastmnn_ndist` configure FastMNN (defaults 50, 20 and 3).

`pca_components`: PCA dimensions of the preprocessing and of PCR.

**Metrics:**

`metrics_compute`, `metrics_compute_scib`, `metrics_compute_logreg`, `metrics_compute_pcr` and `metrics_isolated_labels` switch groups of metrics on or off.

`metrics_k`: neighbours of the kNN-based metrics.

`metrics_neighbors_backend`: `jax` or `pynndescent`.

**Outputs:**

`compute_umap`, and `umap_n_neighbors`, `umap_min_dist`, `umap_spread` and `umap_metric`: UMAP figures.

`export_full_h5ad`: export one `.h5ad` with all embeddings.

`preprocess_cache` and `preprocess_cache_dir`: cache of the preprocessed data.

### Outputs and evaluation

Each output folder gets one embedding per method (`*_embedding.npy`), the metrics table `metrics_summary_<experiment>.csv`, the coverage tables, UMAPs and training plots. `run_manifest.json` and `source_config.json` record the command, the resolved config, the software versions and the status of each method.

- **Integration metrics** (scIB): iLISI, cLISI, kBET, ASW (label and batch), graph connectivity, NMI, ARI, isolated labels and PCR, computed on all cells. kBET is the acceptance rate per cell type, averaged over cell types (`scib_metrics.kbet_per_label`); higher is better.
- **Conformal coverage:** a logistic regression is fitted on the embedding of the reference training cells, calibrated on held-out reference cells, and evaluated on half of the validation cells, which CLEAR never reads during training. The same test cells are used for all methods. `logreg_covgap` is the largest gap between target and empirical coverage over nine target coverages (0.1 to 0.9).

## Reproducing the paper

[docs/RUN_EXPERIMENTS.md](docs/RUN_EXPERIMENTS.md) explains how to run all paper experiments (integration benchmark, annotation, hyperparameter sweeps, and runtime and memory) and how to rebuild the figures and tables. The datasets are not included in the repository.

## Repository layout

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── pixi.toml, pixi.lock         # environment of the paper
├── run_experiments.py           # compatibility wrapper of the benchmark runner
├── docs/
│   └── RUN_EXPERIMENTS.md       # how to reproduce the paper
├── envs/
│   └── fastmnn/                 # R environment of FastMNN
├── paper/                       # paper configs, runners and launchers
├── plots/
│   └── scripts/                 # figures and tables of the paper
└── src/
    └── clear_integration/
        ├── data/                # AnnData preparation
        ├── model/               # CLEARIntegrationModel
        ├── module/              # cVAE and conformal module
        ├── nn/
        ├── paper/               # benchmark runner
        ├── train/               # training loop
        └── utils/               # evaluation and plotting helpers
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
