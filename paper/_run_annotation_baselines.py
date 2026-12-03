#!/usr/bin/env python
"""Annotation experiment for the other integration methods, with the same cells, classifier and calibration as CLEAR.

For each task and seed, the cell subsets come from make_annotation_splits in _run_experiments_annotation.py. The
config must set exclude_calibration_from_integration=true. Only the integration step changes:

- scVI and scANVI learn from the same cells as CLEAR (ref_train + target_fit). Then they embed all the cells of
  the task. The calibration and test cells never enter their training. scANVI gets the labels of the cells that
  it learns from, which are the labels that CLEAR uses, and no other labels.
- Harmony, Scanorama, fastMNN and ComBat cannot embed new cells. They integrate all the cells of the task at the
  same time. They use the batch and never the cell-type label, so the calibration and test cells enter the
  integration in the same way, both without label.

After the integration, the steps are those of the CLEAR runs, with the same functions: a logistic regression on
ref_train (simple) or on ref_train + target_fit (semi_supervised), APS Mondrian calibration on ref_cal or
target_cal, and evaluation on target_unknown. The embedding of these methods does not depend on the cell type, so
each cell has one embedding instead of one per candidate label.

Each method uses the settings of the main benchmark (src/clear_integration/paper/_run_experiments.py) and writes
to <CLEAR output_dir>-baselines/<method>/, with the same files as the CLEAR runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import sys
import traceback
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

PAPER = Path(__file__).resolve().parent
if str(PAPER) not in sys.path:
    sys.path.insert(0, str(PAPER))
import _run_experiments_annotation as ann  # noqa: E402

INDUCTIVE = ("scvi", "scanvi")
TRANSDUCTIVE = ("harmony", "scanorama", "fastmnn", "combat")
METHODS = INDUCTIVE + TRANSDUCTIVE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-file", type=Path, required=True, help="Annotation config (calheldout version).")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--resume", action="store_true", help="Skip runs whose output files already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned runs without loading data.")
    return parser.parse_args()


def output_root(config) -> Path:
    return config.output_dir.parent / f"{config.output_dir.name}-baselines"


def embedding_path(config, run_name: str, name_outputs: bool, method: str) -> Path:
    return config.output_dir / f"{ann._run_prefix(run_name, name_outputs)}{method}_embedding.npy"


def run_completed(config, annotation, run_name: str, name_outputs: bool, method: str) -> bool:
    paths = [embedding_path(config, run_name, name_outputs, method)]
    for scheme in annotation.annotation_schemes:
        for set_method in annotation.set_methods:
            paths.append(ann.prediction_path(config, run_name, name_outputs, scheme, set_method))
            paths.append(ann.metrics_path(config, run_name, name_outputs, scheme, set_method))
    return all(path.exists() for path in paths)


def fit_and_embed(method: str, adata_train, adata_all, config):
    """Train scVI or scANVI on adata_train with the benchmark settings, then embed every cell of adata_all."""
    from clear_integration.paper._run_experiments import scvi_model

    pd = ann.pd
    common = dict(accelerator=config.accelerator, devices=config.lightning_devices, early_stopping=True,
                  gradient_clip_val=1.0)
    adata_train = adata_train.copy()
    adata_all = adata_all.copy()
    if method == "scvi":
        scvi_model.SCVI.setup_anndata(adata_train, layer=config.counts_layer, batch_key=config.batch_key)
        model = scvi_model.SCVI(adata_train, n_hidden=256, n_latent=config.scvi_latent_dim,
                                gene_likelihood=config.scvi_gene_likelihood)
        model.train(max_epochs=config.scvi_max_epochs, batch_size=config.scvi_batch_size or config.batch_size,
                    early_stopping_patience=10, **common)
        return model.get_latent_representation(adata_all).astype(ann.np.float32)

    # scANVI: every training cell keeps its label (CLEAR uses the same labels). No cell outside the training set
    # gives a label: they are all embedded with the unlabeled category.
    label_key, unlabeled = config.cell_type_col, config.scanvi_unlabeled_category
    categories = adata_all.obs[label_key].astype("category").cat.categories.tolist()
    if unlabeled not in categories:
        categories.append(unlabeled)
    adata_train.obs[label_key] = pd.Categorical(adata_train.obs[label_key].astype(str), categories=categories)
    scvi_model.SCANVI.setup_anndata(adata_train, labels_key=label_key, unlabeled_category=unlabeled,
                                    layer=config.counts_layer, batch_key=config.batch_key)
    batch_size = config.scanvi_batch_size or config.batch_size
    try:
        model = scvi_model.SCANVI(adata_train, n_hidden=256, n_latent=config.scanvi_latent_dim)
        model.train(max_epochs=config.scanvi_max_epochs, batch_size=batch_size, early_stopping_patience=20, **common)
    except Exception as exc:
        # Same retry as the benchmark: a last mini-batch of one cell breaks batch normalization.
        if "Expected more than 1 value per channel" not in str(exc):
            raise
        logging.warning("scANVI mini-batch of size 1; retrying with batch_size=%d", int(batch_size * 0.95))
        model = scvi_model.SCANVI(adata_train, n_hidden=256, n_latent=config.scanvi_latent_dim)
        model.train(max_epochs=config.scanvi_max_epochs, batch_size=int(batch_size * 0.95),
                    early_stopping_patience=20, **common)
    adata_all.obs[label_key] = pd.Categorical([unlabeled] * adata_all.n_obs, categories=categories)
    return model.get_latent_representation(adata_all).astype(ann.np.float32)


def integrate(method: str, base_adata, cells_all, integration, config):
    """Embedding of every cell in cells_all (rows in the order of cells_all)."""
    from clear_integration.paper import _run_experiments as rex

    if method in TRANSDUCTIVE:
        runner = {"harmony": rex.run_harmony, "scanorama": rex.run_scanorama, "fastmnn": rex.run_fastmnn,
                  "combat": rex.run_combat}[method]
        return runner(base_adata[cells_all].copy(), config)
    return fit_and_embed(method, base_adata[integration], base_adata[cells_all], config)


@contextmanager
def embedding_scores(embedding, cells_all):
    """Make evaluate_scheme score cells with the method embedding: one embedding per cell, same classifier."""
    np = ann.np
    original = ann._candidate_conditioned_scores

    def scores(adata, eval_indices, config, adata_known, model, integrator, clf, cell_types, candidate_labels):
        eval_indices = np.asarray(eval_indices, dtype=int)
        out = np.zeros((eval_indices.size, len(candidate_labels)), dtype=np.float32)
        if eval_indices.size == 0:
            return out
        positions = np.searchsorted(cells_all, eval_indices)
        if not np.array_equal(cells_all[np.minimum(positions, cells_all.size - 1)], eval_indices):
            raise RuntimeError("Some evaluated cells have no embedding.")
        probs = clf.predict_proba(embedding[positions].astype(np.float32, copy=False))
        class_to_col = {str(label): col for col, label in enumerate(clf.classes_)}
        for pos, label in enumerate(candidate_labels):
            if label in class_to_col:
                out[:, pos] = probs[:, class_to_col[label]]
        return out

    ann._candidate_conditioned_scores = scores
    try:
        yield
    finally:
        ann._candidate_conditioned_scores = original


def run_one(config, annotation, method: str, run_name: str, name_outputs: bool, base_adata, manifest,
            manifest_path):
    np = ann.np
    ann.set_global_seeds(config.seed)
    run_state = manifest.setdefault("runs", {}).setdefault(run_name, {})
    run_state.update(status="running", started_at=run_state.get("started_at") or ann._utc_now())
    ann.write_json_atomic(manifest_path, manifest)

    splits = ann.make_annotation_splits(base_adata, config, annotation, seed=config.seed)
    integration = splits["integration"]
    cells_all = np.union1d(splits["ref_all"], splits["target_all"]).astype(int)
    held_out = np.concatenate([splits["ref_cal"], splits["target_cal"], splits["target_unknown"]])
    if np.intersect1d(integration, held_out).size:
        raise RuntimeError(f"{run_name}: calibration or evaluation cells are in the integration set.")
    if not (np.isin(integration, cells_all).all() and np.isin(held_out, cells_all).all()):
        raise RuntimeError(f"{run_name}: some cells of the splits are outside the task.")

    reference_labels = sorted(base_adata.obs.iloc[splits["ref_all"]][config.cell_type_col].astype(str).unique())
    unknown_labels = base_adata.obs.iloc[splits["target_unknown"]][config.cell_type_col].astype(str)
    skipped_unknown = splits["target_unknown"][~unknown_labels.isin(reference_labels).to_numpy()]

    logging.info("%s | %s: integrating %d cells (%s), embedding %d cells", run_name, method,
                 cells_all.size if method in TRANSDUCTIVE else integration.size,
                 "all cells, no labels" if method in TRANSDUCTIVE else "ref_train + target_fit", cells_all.size)
    embedding = np.asarray(integrate(method, base_adata, cells_all, integration, config), dtype=np.float32)
    if embedding.shape[0] != cells_all.size:
        raise RuntimeError(f"{method} returned {embedding.shape[0]} rows for {cells_all.size} cells.")
    np.save(embedding_path(config, run_name, name_outputs, method), embedding, allow_pickle=False)

    skipped_path = config.output_dir / f"{ann._run_prefix(run_name, name_outputs)}annotation_skipped_unknown.csv"
    ann.save_skipped_unknowns(base_adata, config, skipped_unknown, skipped_path)

    known_latent = embedding[np.searchsorted(cells_all, integration)]
    adata_known = base_adata[integration]
    metrics_tables, prediction_tables, metadata_all = [], [], {}
    with embedding_scores(embedding, cells_all):
        for scheme in annotation.annotation_schemes:
            results = ann.evaluate_scheme(
                scheme=scheme, adata=base_adata, adata_known=adata_known, config=config, annotation=annotation,
                splits=splits, known_indices=integration, known_latent=known_latent, model=None, integrator=None,
                cell_types=None, candidate_labels=reference_labels,
            )
            for set_method in annotation.set_methods:
                predictions, metrics, metadata = results[set_method]
                predictions.insert(0, "set_method", set_method)
                predictions.insert(0, "scheme", scheme)
                predictions.insert(0, "integration_method", method)
                metrics.insert(0, "run_name", run_name)
                metrics.insert(0, "integration_method", method)
                predictions.to_csv(ann.prediction_path(config, run_name, name_outputs, scheme, set_method),
                                   index=False, float_format="%.6f")
                metrics.to_csv(ann.metrics_path(config, run_name, name_outputs, scheme, set_method),
                               index=False, float_format="%.6f")
                prediction_tables.append(predictions)
                metrics_tables.append(metrics)
                metadata_all[f"{scheme}/{set_method}"] = metadata

    run_state.update(
        status="done", finished_at=ann._utc_now(), split_summary=ann._split_summary(base_adata, config, splits),
        annotation=asdict(annotation), candidate_reference_labels=reference_labels,
        skipped_unknown_path=str(skipped_path), schemes=metadata_all, integration_method=method,
        integration_mode="transductive" if method in TRANSDUCTIVE else "inductive",
        n_cells_integrated=int(cells_all.size if method in TRANSDUCTIVE else integration.size),
        n_cells_embedded=int(cells_all.size), embedding_dim=int(embedding.shape[1]),
    )
    ann.write_json_atomic(manifest_path, manifest)
    return ann.pd.concat(metrics_tables, ignore_index=True), ann.pd.concat(prediction_tables, ignore_index=True)


def main() -> None:
    args = parse_args()
    ann.setup_logging()
    config_dict = json.loads(args.config_file.read_text())
    config, annotation = ann.json_args_annotation(
        config_dict, args.experiment_name, config_dir=args.config_file.parent, require_runtime=not args.dry_run,
    )
    if not annotation.exclude_calibration_from_integration:
        raise ValueError("The config must set exclude_calibration_from_integration=true.")
    n_reps = max(1, int(getattr(config, "n_repetitions", 1)))
    base_seed = int(config.seed)
    root = output_root(config)

    if args.dry_run:
        print(f"\nBaseline annotation dry run for {args.experiment_name}")
        print(f"  data_path: {config.data_path}")
        print(f"  schemes: {', '.join(annotation.annotation_schemes)} | set_methods: {', '.join(annotation.set_methods)}")
        print(f"  seeds: {list(range(base_seed, base_seed + n_reps))}")
        for method in args.methods:
            mode = "transductive: all cells, no labels" if method in TRANSDUCTIVE else "inductive: ref_train + target_fit"
            print(f"  - {method:10s} ({mode}) -> {root / method}")
        return

    ann.apply_single_value_hyperparams(config)
    ann.validate_config(config)
    ann.validate_annotation_config(annotation)
    runtime = ann.collect_runtime_environment()
    ann.log_runtime_environment(runtime)
    base_adata = ann.load_and_prepare_data_cached(config)
    name_outputs = n_reps > 1

    any_failed = False
    for method in args.methods:
        method_config = copy.copy(config)
        method_config.output_dir = root / method
        method_config.output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config_file, method_config.output_dir / "annotation_source_config.json")
        manifest, manifest_path = ann.initialize_manifest(
            method_config, annotation, SimpleNamespace(resume=args.resume, overwrite=False),
            args.experiment_name, runtime,
        )
        manifest["integration_method"] = method
        manifest["integration_mode"] = "transductive" if method in TRANSDUCTIVE else "inductive"
        ann.write_json_atomic(manifest_path, manifest)

        metrics_tables, prediction_tables = [], []
        for rep in range(n_reps):
            method_config.seed = base_seed + rep
            run_name = f"{args.experiment_name}_rep{rep}_seed{method_config.seed}" if name_outputs else args.experiment_name
            if args.resume and run_completed(method_config, annotation, run_name, name_outputs, method):
                logging.info("Skipping completed run %s (%s)", run_name, method)
                metrics_df = ann.pd.concat([ann.pd.read_csv(ann.metrics_path(method_config, run_name, name_outputs, s, m))
                                            for s in annotation.annotation_schemes for m in annotation.set_methods])
                predictions_df = ann.pd.concat([ann.pd.read_csv(ann.prediction_path(method_config, run_name, name_outputs, s, m))
                                                for s in annotation.annotation_schemes for m in annotation.set_methods])
            else:
                logging.info("Running %s | %s | seed=%s", method, run_name, method_config.seed)
                try:
                    metrics_df, predictions_df = run_one(method_config, annotation, method, run_name, name_outputs,
                                                         base_adata, manifest, manifest_path)
                except Exception as exc:
                    logging.error("Run %s (%s) failed: %s", run_name, method, exc)
                    logging.error(traceback.format_exc())
                    run_state = manifest.setdefault("runs", {}).setdefault(run_name, {})
                    run_state.update(status="failed", error=str(exc), traceback=traceback.format_exc())
                    ann.write_json_atomic(manifest_path, manifest)
                    any_failed = True
                    continue
                finally:
                    ann._release_gpu_memory()
            metadata = dict(experiment_name=args.experiment_name, variant_name=args.experiment_name,
                            run_name=run_name, repetition=rep, seed=method_config.seed, hyperparams={})
            metrics_tables.append(ann.add_run_metadata(metrics_df, **metadata))
            prediction_tables.append(ann.add_run_metadata(predictions_df, **metadata))
        ann.save_repetition_outputs(method_config, args.experiment_name, metrics_tables, prediction_tables)
        logging.info("Method %s completed for %s.", method, args.experiment_name)

    if any_failed:
        logging.error("At least one baseline run failed. See the manifest of each method.")
        sys.exit(1)


if __name__ == "__main__":
    main()
