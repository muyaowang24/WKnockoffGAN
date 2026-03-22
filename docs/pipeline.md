# Pipeline Overview

KnockoffGAN is organized around a single execution path:

1. `src/r/generate_synthetic_data.R` creates deterministic synthetic data for benchmarking.
2. `src/python/knockoff_gan.py` generates knockoff features from a CSV dataset.
3. `src/r/run_feature_selection.R` runs repeated knockoff-based feature selection and emits structured summaries.
4. `scripts/run_synthetic.sh` and `scripts/run_real_data.sh` wrap the full workflow for common use cases.
5. `notebooks/` consume saved outputs for visualization and reporting.

The original exploratory materials remain in `legacy/` while the restructured workflow becomes the default.
