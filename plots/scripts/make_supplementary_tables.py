#!/usr/bin/env python
"""Write the ten supplementary result tables (one per benchmark task) as LaTeX.

The values come from load_metric_table, the loader of Figures 2-4, so the tables and the figures use the same
runs: means over the five repetitions of metrics_summary_*.csv, with kBET replaced by the kbet_per_label value of
paper/recompute_kbet.py. WorstCovGap is the CovGap column: for each repetition, the largest gap
(target - empirical coverage) over the nine target coverages 0.9, 0.8, ..., 0.1, then averaged.

Bold: the highest value of each metric column at the printed precision (every metric is higher-is-better), and
every WorstCovGap <= 0.01. The output is a separate file to paste into the supplementary material.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from _plotting_common import (
    CLEAR_DIR,
    METHOD_LABELS,
    METHOD_ORDER,
    VALID_COVGAP_THRESHOLD,
    load_metric_table,
    print_warnings,
)

OUTPUT = CLEAR_DIR / "plots" / "latex" / "supplementary_results_tables.tex"
SOURCE_CSV = CLEAR_DIR / "plots" / "results" / "supplementary_results_tables_source_data.csv"

# Column order of the tables already in the supplementary material.
METRIC_COLUMNS = ["iLISI", "cLISI", "kBET", "ASW-L", "ASW-B", "GC", "NMI", "ARI", "IsLa"]
COVGAP_HEADER = "WorstCovGap"

# Captions and labels of the existing tables, so that the \ref commands of the manuscript keep working.
TABLE_META = {
    "MB-assay": ("Results for MB-assay integration challenge.", "tab:MB-assay"),
    "ATAC-assay": ("Results for ATAC-assay integration challenge.", "tab:ATAC-assay"),
    "Kidney-donors": ("Results for Kidney-donors integration challenge.", "tab:Kidney-donors"),
    "Kidney-assay": ("Results for Kidney-assay integration challenge.", "tab:Kidney-assay"),
    "gexV9-donors": ("Results for gexV9-donors integration challenge.", "tab:gexV9-donors"),
    "gexV9-stage": ("Results for gexV9-stage integration challenge.", "tab:gexV9-stage"),
    "Immune-donors": ("Results for immune-donors integration challenge.", "tab:immune-batch"),
    "Immune-assay": ("Results for immune-assay integration challenge.", "tab:immune-assay"),
    "Immune-stage": ("Results for immune-stage integration challenge.", "tab:immune-stage"),
    "Hypo-assay": ("Results for Hypo-assay integration challenge.", "tab:hypo-assay"),
}

FOOTNOTES = (
    r"\textsuperscript{a} Largest gap between target and empirical coverage over the nine target coverages "
    r"$0.9, 0.8, \ldots, 0.1$, averaged over five repetitions. "
    r"Exchangeability is considered achieved for values $\leq 0.01$ due to the in expectation condition "
    r"(see methods). Negative values denote empirical coverage greater than the theoretical value. \\" "\n"
    r"\textsuperscript{b} kBET acceptance rate computed per cell type and averaged over cell types "
    r"(higher is better). \\"
)


def fmt(value: float, decimals: int) -> str:
    return "NA" if pd.isna(value) else f"{value:.{decimals}f}"


def table_for(task: str, rows: pd.DataFrame) -> str:
    caption, label = TABLE_META[task]
    rows = rows.set_index("MethodKey").reindex([m for m in METHOD_ORDER if m in set(rows["MethodKey"])])

    best = {col: rows[col].round(2).max() for col in METRIC_COLUMNS}
    header_cells = [r"\textbf{Method}"]
    for col in METRIC_COLUMNS:
        header_cells.append(rf"\textbf{{{col}}}" + (r"\textsuperscript{b}" if col == "kBET" else ""))
    header_cells.append(rf"\textbf{{{COVGAP_HEADER}}}\textsuperscript{{a}}")

    body = []
    for key, row in rows.iterrows():
        name = METHOD_LABELS[key]
        name = r"\underline{CLEAR}" if name == "CLEAR" else name
        cells = [f"{name:<20}"]
        for col in METRIC_COLUMNS:
            text = fmt(row[col], 2)
            if not pd.isna(row[col]) and np.isclose(round(row[col], 2), best[col]):
                text = rf"\textbf{{{text}}}"
            cells.append(text)
        cov = row["CovGap"]
        text = fmt(cov, 3)
        if not pd.isna(cov) and cov <= VALID_COVGAP_THRESHOLD:
            text = rf"\textbf{{{text}}}"
        cells.append(text)
        body.append(" & ".join(cells) + r"   \\")

    n_cols = 1 + len(METRIC_COLUMNS) + 1
    return "\n".join([
        r"\begin{table}[t]",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "r" * (n_cols - 1) + "}",
        r"\toprule",
        " & ".join(header_cells) + r"  \\",
        r"\hline",
        *body,
        r"\bottomrule",
        r"\end{tabular*}",
        r"\begin{flushleft}",
        FOOTNOTES,
        r"\end{flushleft}",
        r"\end{table}",
    ])


def main() -> None:
    df, loaded, warnings = load_metric_table(require_covgap=True)
    missing = [col for col in METRIC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing metrics: {', '.join(missing)}")

    tasks = [task for task in df["Task"].cat.categories if task in TABLE_META]
    unknown = sorted(set(df["Task"].astype(str)) - set(TABLE_META))
    if unknown:
        raise ValueError(f"No caption/label for task(s): {', '.join(unknown)}")

    blocks = [
        "% Generated by plots/scripts/make_supplementary_tables.py; do not edit by hand.",
        "% Values: means over five repetitions, from the same runs as Figures 2-4. Requires booktabs.",
        "",
    ]
    for task in tasks:
        blocks.append(table_for(task, df[df["Task"] == task]))
        blocks.append("")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(blocks), encoding="utf-8")

    cols = ["Task", "Method"] + METRIC_COLUMNS + ["kBET_std", "kBET_legacy", "CovGap"]
    df[cols].rename(columns={"CovGap": COVGAP_HEADER}).to_csv(SOURCE_CSV, index=False, float_format="%.6f")

    print_warnings(warnings)
    print(f"Wrote {len(tasks)} tables to {OUTPUT}")
    print(f"Wrote source data to {SOURCE_CSV}")


if __name__ == "__main__":
    main()
