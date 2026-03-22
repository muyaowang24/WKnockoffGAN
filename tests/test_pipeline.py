import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_command(command):
    subprocess.run(command, cwd=ROOT, check=True)


def test_synthetic_pipeline_produces_outputs():
    run_command(["bash", "scripts/smoke_test.sh"])

    selection_path = ROOT / "results" / "smoke_selection.json"
    summary_path = ROOT / "results" / "smoke_selection_summary.csv"

    assert selection_path.exists()
    assert summary_path.exists()

    payload = json.loads(selection_path.read_text())
    assert "features_selected" in payload
    assert "summary" in payload
    assert isinstance(payload["features_selected"], list)


def test_python_cli_rejects_missing_target():
    result = subprocess.run(
        [
            "python3",
            "src/python/knockoff_gan.py",
            "--input",
            "data/raw/diabetes_binary_health_indicators_BRFSS2015.csv",
            "--output",
            "results/invalid.csv",
            "--target",
            "missing_column",
            "--iterations",
            "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "Target column" in (result.stderr + result.stdout)
