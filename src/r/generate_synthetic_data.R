#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(argparse)
  library(jsonlite)
})

init_arg <- function() {
  parser <- ArgumentParser(description = "Generate deterministic synthetic data for KnockoffGAN.")
  parser$add_argument("--output-csv", required = TRUE, type = "character", help = "Output CSV file.")
  parser$add_argument("--output-json", required = TRUE, type = "character", help = "Output JSON metadata file.")
  parser$add_argument("--target", default = "label", type = "character", help = "Target column name.")
  parser$add_argument("--seed", default = 424L, type = "integer", help = "Random seed.")
  parser$add_argument("--n", default = 2000L, type = "integer", help = "Number of samples.")
  parser$add_argument("--p", default = 100L, type = "integer", help = "Number of features.")
  parser$add_argument("--k", default = 10L, type = "integer", help = "Number of relevant features.")
  parser$add_argument("--rho", default = 0.20, type = "double", help = "Toeplitz covariance parameter.")
  parser$add_argument("--amplitude", default = 15.0, type = "double", help = "Signal amplitude.")
  parser
}

args <- init_arg()$parse_args()

set.seed(args$seed)

mu <- rep(0, args$p)
sigma <- toeplitz(args$rho ^ (0:(args$p - 1)))
x <- matrix(rnorm(args$n * args$p), args$n) %*% chol(sigma)

nonzero <- sample(args$p, args$k)
beta <- args$amplitude * (1:args$p %in% nonzero) / sqrt(args$n)
invlogit <- function(values) exp(values) / (1 + exp(values))
y_sample <- function(matrix_x) rbinom(args$n, prob = invlogit(matrix_x %*% beta), size = 1)
y <- factor(y_sample(x), levels = c(0, 1), labels = c("A", "B"))

df <- as.data.frame(x)
df[[args$target]] <- y
write.csv(df, file = args$output_csv, row.names = FALSE)

features <- names(df)[names(df) != args$target]
payload <- list(
  features_selected = features[nonzero],
  features = features,
  target = args$target,
  n = args$n,
  p = args$p,
  k = args$k,
  seed = args$seed
)

writeLines(toJSON(payload, auto_unbox = TRUE, pretty = TRUE), con = args$output_json)

message(sprintf(
  "Generated %d samples with %d features; relevant variables: %s",
  nrow(df),
  length(features),
  paste(features[nonzero], collapse = ", ")
))
