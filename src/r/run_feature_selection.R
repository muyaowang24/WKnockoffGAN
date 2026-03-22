#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(argparse)
  library(jsonlite)
  library(knockoff)
})

init_arg <- function() {
  parser <- ArgumentParser(description = "Run knockoff-based feature selection with optional GAN knockoffs.")
  parser$add_argument("--input", required = TRUE, type = "character", help = "Input CSV path.")
  parser$add_argument("--output", required = TRUE, type = "character", help = "Output JSON summary path.")
  parser$add_argument("--target", required = TRUE, type = "character", help = "Target column name.")
  parser$add_argument("--knockoff-input", type = "character", help = "Optional existing knockoff CSV to reuse.")
  parser$add_argument("--knockoff-output", type = "character", help = "Optional path for generated knockoff CSV.")
  parser$add_argument("--python-exe", default = "python3", type = "character", help = "Python interpreter to use.")
  parser$add_argument("--python-script", default = "src/python/knockoff_gan.py", type = "character", help = "Knockoff generator script.")
  parser$add_argument("--iterations", default = 2000L, type = "integer", help = "GAN training iterations.")
  parser$add_argument("--replications", default = 20L, type = "integer", help = "Number of repeated selection runs.")
  parser$add_argument("--fdr", default = 0.10, type = "double", help = "Target false discovery rate.")
  parser$add_argument("--use-gan", default = 1L, type = "integer", choices = c(0L, 1L), help = "Use GAN knockoffs when 1.")
  parser$add_argument("--scale", default = 1L, type = "integer", choices = c(0L, 1L), help = "Scale features for Python knockoff generation.")
  parser$add_argument("--stat", default = "rf", type = "character", choices = c("rf", "glm"), help = "Importance statistic.")
  parser$add_argument("--seed", default = 424L, type = "integer", help = "Random seed.")
  parser$add_argument("--summary-csv", type = "character", help = "Optional CSV summary path.")
  parser
}

get_selected_features <- function(selected_list, num_features, max_iteration) {
  selected_counts <- matrix(0, nrow = 1, ncol = num_features)
  for (selection in selected_list) {
    if (length(selection) > 0) {
      selected_counts[1, selection] <- selected_counts[1, selection] + 1
    }
  }
  which(selected_counts[1, ] > (max_iteration * 0.5))
}

run_python_knockoff <- function(args, knockoff_output) {
  command_args <- c(
    args$python_script,
    "--input", args$input,
    "--output", knockoff_output,
    "--target", args$target,
    "--iterations", as.character(args$iterations),
    "--batch-size", "256",
    "--scale", as.character(args$scale),
    "--seed", as.character(args$seed)
  )

  status <- system2(args$python_exe, args = command_args)
  if (!identical(status, 0L)) {
    stop("Python knockoff generator failed.", call. = FALSE)
  }

  read.csv(knockoff_output)
}

args <- init_arg()$parse_args()
set.seed(args$seed)

df <- read.csv(args$input)
if (!(args$target %in% names(df))) {
  stop(sprintf("Target column '%s' not found in %s", args$target, args$input), call. = FALSE)
}

features <- names(df)[names(df) != args$target]
x <- as.matrix(df[, features])
y_raw <- df[, args$target]

if (length(unique(y_raw)) != 2) {
  stop(sprintf("Target column '%s' must be binary.", args$target), call. = FALSE)
}

y_factor <- as.factor(y_raw)
y_numeric <- as.numeric(y_factor) - 1L

selected_list <- list()
thresholds <- numeric(args$replications)
knockoff_path <- args$knockoff_output
if (is.null(knockoff_path) || !nzchar(knockoff_path)) {
  knockoff_path <- tempfile(fileext = ".csv")
}
precomputed_knockoffs <- NULL
if (!is.null(args$knockoff_input) && nzchar(args$knockoff_input)) {
  precomputed_knockoffs <- read.csv(args$knockoff_input)
}
dir.create(dirname(args$output), recursive = TRUE, showWarnings = FALSE)
if (!is.null(args$summary_csv) && nzchar(args$summary_csv)) {
  dir.create(dirname(args$summary_csv), recursive = TRUE, showWarnings = FALSE)
}
dir.create(dirname(knockoff_path), recursive = TRUE, showWarnings = FALSE)

for (iteration in seq_len(args$replications)) {
  if (args$use_gan == 1L) {
    df_knockoff <- if (!is.null(precomputed_knockoffs)) precomputed_knockoffs else run_python_knockoff(args, knockoff_path)
    x_knockoff <- as.matrix(df_knockoff[, names(df_knockoff) != args$target])
  } else {
    mu <- rep(0, ncol(x))
    rho <- 0.10
    sigma <- toeplitz(rho ^ (0:(ncol(x) - 1)))
    diag_s <- create.solve_asdp(sigma)
    x_knockoff <- create.gaussian(x, mu, sigma, diag_s = diag_s)
  }

  w_stats <- if (args$stat == "rf") {
    stat.random_forest(x, x_knockoff, y_factor, family = "binomial")
  } else {
    stat.glmnet_coefdiff(x, x_knockoff, y_numeric, family = "binomial")
  }

  threshold <- knockoff.threshold(w_stats, fdr = args$fdr, offset = 1)
  thresholds[iteration] <- threshold
  selected_list[[iteration]] <- which(w_stats >= threshold)
}

selected_final <- get_selected_features(selected_list, ncol(x), length(selected_list))
summary_df <- data.frame(
  feature = features,
  selected = features %in% features[selected_final],
  selection_frequency = vapply(
    seq_along(features),
    function(index) sum(vapply(selected_list, function(entry) index %in% entry, logical(1))),
    numeric(1)
  ) / length(selected_list)
)

payload <- list(
  input = normalizePath(args$input, winslash = "/", mustWork = FALSE),
  target = args$target,
  stat = args$stat,
  fdr = args$fdr,
  replications = args$replications,
  use_gan = as.logical(args$use_gan),
  gan_iterations = args$iterations,
  features_selected = unname(features[selected_final]),
  features = unname(features),
  thresholds = unname(thresholds),
  summary = summary_df
)

writeLines(toJSON(payload, auto_unbox = TRUE, pretty = TRUE), con = args$output)
if (!is.null(args$summary_csv) && nzchar(args$summary_csv)) {
  write.csv(summary_df, file = args$summary_csv, row.names = FALSE)
}
