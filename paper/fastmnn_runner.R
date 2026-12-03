#!/usr/bin/env Rscript
# Run the official batchelor::fastMNN on a matrix written by run_fastmnn() in _run_experiments.py.
# Usage: Rscript fastmnn_runner.R <input_dir> <output_dir> <diagnostics_dir> <seed> <d> <k> <ndist>
# Any problem stops the script with a non-zero exit code: there is no fallback to uncorrected data.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 7L)
input_dir <- args[1]
output_dir <- args[2]
diagnostics_dir <- args[3]
seed <- as.integer(args[4])
d <- as.integer(args[5])
k <- as.integer(args[6])
ndist <- as.numeric(args[7])

suppressPackageStartupMessages({
  library(Matrix)
  library(batchelor)
  library(SingleCellExperiment)
})

read_binary <- function(name, what, size) {
  path <- file.path(input_dir, name)
  con <- file(path, "rb")
  on.exit(close(con))
  readBin(con, what = what, n = file.size(path) %/% size, size = size)
}

dims <- as.integer(readLines(file.path(input_dir, "dims.txt")))
n_genes <- dims[1]
n_cells <- dims[2]

# Compressed-column arrays of the genes-by-cells matrix.
expression <- new(
  "dgCMatrix",
  i = read_binary("indices.bin", "integer", 4L),
  p = read_binary("indptr.bin", "integer", 4L),
  x = read_binary("data.bin", "numeric", 4L),
  Dim = c(n_genes, n_cells),
  Dimnames = list(paste0("gene", seq_len(n_genes)), paste0("cell", seq_len(n_cells)))
)
batches <- readLines(file.path(input_dir, "batches.txt"))
stopifnot(length(batches) == n_cells, length(unique(batches)) >= 2L)

set.seed(seed)
corrected <- batchelor::fastMNN(expression, batch = batches, k = k, d = d, ndist = ndist, cos.norm = TRUE)

embedding <- reducedDim(corrected, "corrected")
# fastMNN restores the input order; check it instead of assuming it.
stopifnot(identical(rownames(embedding), colnames(expression)), all(is.finite(embedding)))

con <- file(file.path(output_dir, "embedding.bin"), "wb")
writeBin(as.vector(embedding), con, size = 8L)  # column-major
close(con)
writeLines(as.character(dim(embedding)), file.path(output_dir, "embedding_dims.txt"))

# Diagnostics: pairs, batch size, skipped merges and lost variance of each merge step (batchelor merge.info).
merge_info <- metadata(corrected)$merge.info
lost_var <- as.matrix(merge_info$lost.var)
colnames(lost_var) <- paste0("lost_var_", colnames(lost_var))
summary_table <- data.frame(
  step = seq_len(nrow(merge_info)),
  left = vapply(merge_info$left, paste, "", collapse = "+"),
  right = vapply(merge_info$right, paste, "", collapse = "+"),
  n_pairs = vapply(merge_info$pairs, nrow, 0L),
  batch_size = merge_info$batch.size,
  skipped = merge_info$skipped,
  lost_var,
  check.names = FALSE
)
write.csv(summary_table, file.path(diagnostics_dir, "merge_summary.csv"), row.names = FALSE)
writeLines(
  c(sprintf("seed=%d d=%d k=%d ndist=%s cos.norm=TRUE merge.order=NULL auto.merge=FALSE", seed, d, k, ndist),
    capture.output(sessionInfo())),
  file.path(diagnostics_dir, "session_info.txt")
)
