#!/usr/bin/env python
"""Write the five hyperparameter-sensitivity tables (DKD) as LaTeX, with kBET from kbet_per_label.

Values: metrics_all_repetitions_pruebas-<sweep>.csv (one run per configuration) for iLISI, cLISI and ARI, and
kbet_per_label_summary.csv of paper/recompute_kbet.py for kBET (acceptance rate per cell type, averaged over cell
types; higher is better). Captions, labels and layout are those of the tables already in the manuscript.

Usage: python make_hyperparam_tables.py [--root PROJECT_FOLDER]   (default: this repository)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _plotting_common import CLEAR_DIR

T_ROWS = [1.0, 0.8, 0.1, 0.01, 0.001]
T_LABELS = ["1.0", "0.8", "0.1", "0.01", "0.001"]

_CAPTION_TAIL = (
    "We assess two key batch mixing metrics (iLISI, kBET), and two key biological conservation metrics (cLISI, ARI)"
)
SWEEPS = [
    {
        "sweep": "pruebas-beta", "param": "beta", "values": [0.8, 1.5, 2.0],
        "headers": [r"$\mathbf{\beta=0.8}$", r"$\mathbf{\beta=1.5}$", r"$\mathbf{\beta=2.0}$"],
        "label": "tab:hyper-beta",
        "caption": "Hyperparameter sensitivity analysis for the diabetic kidney disease (DKD) integration task. "
                   r"Performance metrics are reported for varying configurations of the KL regularization parameter "
                   r"(\(\beta\)) on columns, and temperature parameter (\(T\)) on rows. " + _CAPTION_TAIL +
                   r" across three distinct $\beta$ regimes ($\beta=\{0.8, 1.5, 2.0\}$).",
    },
    {
        "sweep": "pruebas-CG_start", "param": "epochs_CG_start", "values": [1, 15, 30],
        "headers": [r"Starting Epoch$=1$", r"Epoch$=15$", r"Epoch$=30$"],
        "label": "tab:hyper-epoch",
        "caption": "Hyperparameter sensitivity analysis for the diabetic kidney disease (DKD) integration task. "
                   "Performance metrics are reported for different number of epoch of warm-up using only the ELBO "
                   r"loss on columns, and temperature parameter (\(T\)) on rows. " + _CAPTION_TAIL +
                   r" across three distinct starting epochs: $\{1, 15, 30\}$.",
    },
    {
        "sweep": "pruebas-lambda", "param": "lambda_size", "values": [0.75, 1.0, 2.0],
        "headers": [r"$\mathbf{\lambda=0.75}$", r"$\mathbf{\lambda=1.0}$", r"$\mathbf{\lambda=2.0}$"],
        "label": "tab:hyper-lambda",
        "caption": "Hyperparameter sensitivity analysis for the diabetic kidney disease (DKD) integration task. "
                   "Performance metrics are reported for varying configurations of the conformal regularization "
                   r"parameter (\(\lambda\)) on columns, and temperature parameter (\(T\)) on rows. " + _CAPTION_TAIL +
                   r" across three distinct $\lambda$ regimes ($\lambda=\{0.75, 1.0, 2.0\}$).",
    },
    {
        "sweep": "pruebas-gamma", "param": "gamma_tau_align", "values": [0.5, 1.5, 2.5],
        "headers": [r"$\mathbf{\gamma=0.5}$", r"$\mathbf{\gamma=1.5}$", r"$\mathbf{\gamma=2.5}$"],
        "label": "tab:hyper-gamma",
        "caption": "Hyperparameter sensitivity analysis for the diabetic kidney disease (DKD) integration task. "
                   r"Performance metrics are reported for varying configurations of the CER's strenght (\(\gamma\)) "
                   r"on columns, and temperature parameter (\(T\)) on rows. " + _CAPTION_TAIL +
                   r" across three distinct $\gamma$ regimes ($\gamma=\{0.5, 1.5, 2.5\}$).",
    },
    {
        "sweep": "pruebas-batch-size", "param": "batch_size", "values": [256, 512, 1024],
        "headers": [r"Batch Size$=256$", r"Batch Size$=512$", r"Batch Size$=1024$"],
        "label": "tab:hyper-batch",
        "caption": "Hyperparameter sensitivity analysis for the diabetic kidney disease (DKD) integration task. "
                   r"Performance metrics are reported for different batch sizes on columns, and temperature "
                   r"parameter (\(T\)) on rows. " + _CAPTION_TAIL + r" across three distinct sizes : $\{256, 512, 1024\}$.",
    },
]
# (column, header, decimals)
METRICS = [("iLISI", "iLISI", 3), ("cLISI", "cLISI", 2), ("ari", "ARI", 2), ("kBET", "kBET", 3)]


def load_sweep(root: Path, sweep: str) -> pd.DataFrame:
    exp_dir = root / "results" / "hyperparams" / "diabetic-kidney" / f"experimento-{sweep}"
    metrics = pd.read_csv(exp_dir / f"metrics_all_repetitions_{sweep}.csv")
    metrics = metrics[metrics["method"] == "conftr"].rename(columns={"kBET": "kBET_legacy"})
    kbet = pd.read_csv(exp_dir / "kbet_per_label_summary.csv")
    kbet = kbet[kbet["method"] == "conftr"].set_index("variant")["kBET_mean"]
    metrics["kBET"] = metrics["variant"].map(kbet)
    if metrics["kBET"].isna().any():
        missing = metrics.loc[metrics["kBET"].isna(), "variant"].tolist()
        raise ValueError(f"{sweep}: no kbet_per_label value for {missing}")
    return metrics


def cell(df: pd.DataFrame, param: str, value: float, t: float, column: str, decimals: int) -> str:
    sel = df[(df[param].astype(float).round(6) == round(float(value), 6))
             & (df["conf_T_max_decay"].astype(float).round(6) == round(t, 6))]
    if len(sel) != 1:
        raise ValueError(f"{param}={value}, T={t}: {len(sel)} rows")
    return f"{float(sel[column].iloc[0]):.{decimals}f}"


def table(spec: dict, df: pd.DataFrame) -> str:
    n = len(METRICS)
    lines = [
        r"\begin{table}[h]",
        rf"\caption{{{spec['caption']}}}",
        rf"\label{{{spec['label']}}}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "@{\\quad}".join(["c" * n] * 3) + "}",
        r"\toprule",
        "   & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{h}}}" for h in spec["headers"]) + r" \\",
        "   " + " ".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(3)),
        r"\textbf{T} & " + " & ".join([h for _, h, _ in METRICS] * 3) + r" \\",
        r"\midrule",
    ]
    for t, t_label in zip(T_ROWS, T_LABELS):
        cells = [cell(df, spec["param"], v, t, col, dec) for v in spec["values"] for col, _, dec in METRICS]
        lines.append(f"{t_label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{table}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=CLEAR_DIR, help="CLEAR folder whose sweep results are used.")
    args = parser.parse_args()
    root = args.root.resolve()

    blocks = [
        "% Generated by plots/scripts/make_hyperparam_tables.py; do not edit by hand.",
        f"% Sweep results: {root.name}/results/hyperparams/diabetic-kidney. kBET: acceptance rate per cell type,",
        "% averaged over cell types (scib_metrics.kbet_per_label, 90 neighbours); higher is better.",
        "",
    ]
    rows = []
    for spec in SWEEPS:
        df = load_sweep(root, spec["sweep"])
        blocks += [table(spec, df), ""]
        rows.append(df.assign(sweep=spec["sweep"])[["sweep", "variant", spec["param"], "conf_T_max_decay",
                                                       "iLISI", "cLISI", "ari", "kBET", "kBET_legacy"]])
    out_tex = CLEAR_DIR / "plots" / "latex" / f"supplementary_hyperparam_tables_{root.name}.tex"
    out_csv = CLEAR_DIR / "plots" / "results" / f"supplementary_hyperparam_tables_{root.name}_source_data.csv"
    out_tex.write_text("\n".join(blocks), encoding="utf-8")
    pd.concat(rows, ignore_index=True).to_csv(out_csv, index=False, float_format="%.6f")
    print(f"Wrote {out_tex}\nWrote {out_csv}")


if __name__ == "__main__":
    main()
