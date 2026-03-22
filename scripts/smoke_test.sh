#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

Rscript "${ROOT_DIR}/src/r/generate_synthetic_data.R" \
  --output-csv "${ROOT_DIR}/data/generated/smoke_synthetic.csv" \
  --output-json "${ROOT_DIR}/results/smoke_ground_truth.json" \
  --target label \
  --n 200 \
  --p 20 \
  --k 5

"${PYTHON_BIN}" "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --input "${ROOT_DIR}/data/generated/smoke_synthetic.csv" \
  --output "${ROOT_DIR}/results/smoke_knockoffs.csv" \
  --target label \
  --iterations 5 \
  --batch-size 64 \
  --scale 1

Rscript "${ROOT_DIR}/src/r/run_feature_selection.R" \
  --input "${ROOT_DIR}/data/generated/smoke_synthetic.csv" \
  --output "${ROOT_DIR}/results/smoke_selection.json" \
  --summary-csv "${ROOT_DIR}/results/smoke_selection_summary.csv" \
  --knockoff-input "${ROOT_DIR}/results/smoke_knockoffs.csv" \
  --knockoff-output "${ROOT_DIR}/results/smoke_knockoffs.csv" \
  --target label \
  --python-exe "${PYTHON_BIN}" \
  --python-script "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --iterations 5 \
  --replications 2 \
  --fdr 0.10 \
  --stat rf \
  --scale 1
