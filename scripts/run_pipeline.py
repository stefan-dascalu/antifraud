import sys
import subprocess
from pathlib import Path


def run_step(script_name: str, description: str) -> None:
    """execute a python pipeline step and verify exit code."""
    print(f"\n==================================================")
    print(f"[RUNNING STEP] {description}")
    print(f"==================================================")

    venv_python = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "python"
    script_path = Path(__file__).resolve().parent / script_name

    cmd = [str(venv_python), "-u", str(script_path)]
    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"FAILED: Step {script_name} failed with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"SUCCESS: Step {script_name} completed cleanly.")


def run_tests() -> None:
    """execute full pytest test suite."""
    print(f"\n==================================================")
    print(f"[RUNNING TEST SUITE] pytest tests/")
    print(f"==================================================")

    venv_pytest = Path(__file__).resolve().parent.parent / ".venv" / "bin" / "pytest"
    tests_dir = Path(__file__).resolve().parent.parent / "tests"

    cmd = [str(venv_pytest), str(tests_dir)]
    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"FAILED: Pytest suite failed with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"SUCCESS: All unit tests passed cleanly.")


def main() -> None:
    print("starting full automated end-to-end execution of aml fraud pipeline...")

    # step 1: generate dataset
    run_step("01_prepare_sample_data.py", "1. Raw Dataset Preparation")

    # step 2: pyspark feature engineering
    run_step("03_build_features.py", "2. PySpark Feature Engineering & Parquet Export")

    # step 3: model training, time series cv, ks test & shap
    run_step("04_train_models.py", "3. Model Training, TimeSeries CV, KS Test & SHAP")

    # step 4: graph cycle detection
    run_step("05_detect_cycles.py", "4. PySpark Self-Join Cycle Detection")

    # step 5: run pytest suite
    run_tests()

    print("\n==================================================")
    print("ALL PIPELINE STEPS AND TESTS COMPLETED SUCCESSFULLY!")
    print("==================================================")


if __name__ == "__main__":
    main()
