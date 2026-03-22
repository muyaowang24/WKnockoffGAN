# KnockoffGAN

KnockoffGAN is a research repository for GAN-based high-dimensional feature selection using a mixed R and Python pipeline. The repo is now organized around a CLI-first workflow so the method can be reproduced without relying on notebooks as hidden execution state.

## Repository layout

```text
.
├── data/
│   ├── generated/   # synthetic datasets and temporary pipeline inputs
│   ├── raw/         # committed real datasets used by the paper/project
│   └── examples/    # optional small examples
├── docs/            # method notes, provenance, and pipeline documentation
├── legacy/          # archived original scripts retained during migration
├── notebooks/       # analysis notebooks and narrative inspection
├── results/         # generated JSON, CSV summaries, and knockoff outputs
├── scripts/         # top-level runnable entrypoints
├── src/
│   ├── python/      # GAN knockoff generation
│   └── r/           # synthetic data generation and feature selection
└── tests/           # smoke tests and interface checks
```

## Quickstart

1. Create Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Install the required R packages:

```r
install.packages(c("argparse", "jsonlite", "knockoff", "ranger", "glmnet"))
```

3. Run the synthetic pipeline:

```bash
bash scripts/run_synthetic.sh
```

This produces:

- `data/generated/synthetic_data.csv`
- `results/synthetic_ground_truth.json`
- `results/synthetic_knockoffs.csv`
- `results/synthetic_selection.json`
- `results/synthetic_selection_summary.csv`

## Primary pipeline

The authoritative execution path is:

1. Generate or load a CSV dataset with a binary target column.
2. Generate knockoff features with `src/python/knockoff_gan.py`.
3. Run knockoff-based feature selection with `src/r/run_feature_selection.R`.
4. Inspect machine-readable outputs in `results/`.
5. Use notebooks only for analysis or presentation.

## Command reference

Generate synthetic data:

```bash
Rscript src/r/generate_synthetic_data.R \
  --output-csv data/generated/synthetic_data.csv \
  --output-json results/synthetic_ground_truth.json \
  --target label
```

Generate knockoffs:

```bash
python3 src/python/knockoff_gan.py \
  --input data/generated/synthetic_data.csv \
  --output results/synthetic_knockoffs.csv \
  --target label \
  --iterations 2000 \
  --batch-size 256 \
  --scale 1
```

Run feature selection:

```bash
Rscript src/r/run_feature_selection.R \
  --input data/generated/synthetic_data.csv \
  --output results/synthetic_selection.json \
  --summary-csv results/synthetic_selection_summary.csv \
  --knockoff-input results/synthetic_knockoffs.csv \
  --knockoff-output results/synthetic_knockoffs.csv \
  --target label \
  --python-exe python3 \
  --python-script src/python/knockoff_gan.py \
  --iterations 2000 \
  --replications 10 \
  --fdr 0.10 \
  --stat rf
```

Run the real dataset pipeline:

```bash
bash scripts/run_real_data.sh
```

If your preferred Python environment is not the default `python3`, run the wrapper scripts with `PYTHON_BIN=/path/to/python`.

Run smoke tests:

```bash
pytest tests/test_pipeline.py
```

## Notebooks

The notebooks in `notebooks/` are retained as supporting research artifacts. They should read from saved files in `data/` and `results/`; the CLI scripts above are the source of truth for execution.

## Real dataset

The diabetes dataset is committed at `data/raw/diabetes_binary_health_indicators_BRFSS2015.csv` to preserve reproducibility for this research archive. Provenance notes are documented in `docs/dataset_provenance.md`.

## GitHub publication checklist

1. Review outputs and remove any unnecessary large generated files from `results/`.
2. Initialize Git locally if needed: `git init -b main`.
3. Commit the restructured project with README, docs, and reproducibility files.
4. Create a GitHub repository and add the remote.
5. Push with `git push -u origin main`.
