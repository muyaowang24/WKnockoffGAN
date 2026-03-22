#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

Rscript "${ROOT_DIR}/src/r/generate_synthetic_data.R" \
  --output-csv "${ROOT_DIR}/data/generated/synthetic_data.csv" \
  --output-json "${ROOT_DIR}/results/synthetic_ground_truth.json" \
  --target label

"${PYTHON_BIN}" "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --input "${ROOT_DIR}/data/generated/synthetic_data.csv" \
  --output "${ROOT_DIR}/results/synthetic_knockoffs.csv" \
  --target label \
  --iterations 2000 \
  --batch-size 256 \
  --scale 1

Rscript "${ROOT_DIR}/src/r/run_feature_selection.R" \
  --input "${ROOT_DIR}/data/generated/synthetic_data.csv" \
  --output "${ROOT_DIR}/results/synthetic_selection.json" \
  --summary-csv "${ROOT_DIR}/results/synthetic_selection_summary.csv" \
  --knockoff-input "${ROOT_DIR}/results/synthetic_knockoffs.csv" \
  --knockoff-output "${ROOT_DIR}/results/synthetic_knockoffs.csv" \
  --target label \
  --python-exe "${PYTHON_BIN}" \
  --python-script "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --iterations 2000 \
  --replications 10 \
  --fdr 0.10 \
  --stat rf \
  --scale 1
