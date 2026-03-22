#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --input "${ROOT_DIR}/data/raw/diabetes_binary_health_indicators_BRFSS2015.csv" \
  --output "${ROOT_DIR}/results/real_data_knockoffs.csv" \
  --target Diabetes_binary \
  --iterations 2000 \
  --batch-size 256 \
  --scale 1

Rscript "${ROOT_DIR}/src/r/run_feature_selection.R" \
  --input "${ROOT_DIR}/data/raw/diabetes_binary_health_indicators_BRFSS2015.csv" \
  --output "${ROOT_DIR}/results/real_data_selection.json" \
  --summary-csv "${ROOT_DIR}/results/real_data_selection_summary.csv" \
  --knockoff-input "${ROOT_DIR}/results/real_data_knockoffs.csv" \
  --knockoff-output "${ROOT_DIR}/results/real_data_knockoffs.csv" \
  --target Diabetes_binary \
  --python-exe "${PYTHON_BIN}" \
  --python-script "${ROOT_DIR}/src/python/knockoff_gan.py" \
  --iterations 2000 \
  --replications 10 \
  --fdr 0.10 \
  --stat rf \
  --scale 1
