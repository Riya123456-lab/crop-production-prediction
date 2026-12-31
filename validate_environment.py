import sys
import subprocess
import importlib
from importlib.metadata import version
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

REQUIREMENTS_FILE = BASE_DIR / "requirements.txt"

MODEL_FILE = OUTPUT_DIR / "models" / "random_forest_model.pkl"

PREDICTION_FILE = OUTPUT_DIR / "model_predictions.csv"

REPORT_FILE = OUTPUT_DIR / "environment_validation_report.txt"

REPORT_LINES: list[str] = []
RESULTS: dict[str, bool] = {}

PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "openpyxl": "openpyxl",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "joblib": "joblib",
    "cloudpickle": "cloudpickle",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "pycountry": "pycountry",
    "streamlit": "streamlit",
    "mysql-connector-python": "mysql.connector",
}

EXPECTED_VERSIONS = {
    "numpy": "2.3.5",
    "pandas": "2.2.3",
    "openpyxl": "3.1.5",
    "scipy": "1.17.0",
    "scikit-learn": "1.6.1",
    "joblib": "1.5.3",
    "cloudpickle": "3.1.1",
    "mysql-connector-python": "9.7.0",
    "matplotlib": "3.10.8",
    "seaborn": "0.13.2",
    "plotly": "6.9.0",
    "pycountry": "24.6.1",
    "streamlit": "1.69.0",
}


# Record the terminal message for the environment report.
def write_message(message: str) -> None:
    print(message)
    REPORT_LINES.append(message)


# Separate validation sections in the terminal and the report.
def show_heading(heading: str) -> None:
    write_message("\n" + "=" * 65)
    write_message(heading)
    write_message("=" * 65)


# Save an individual check's outcome for the final summary.
def record_result(name: str, passed: bool) -> None:
    RESULTS[name] = passed

    status = "PASS" if passed else "FAIL"
    write_message(f"{status}: {name}")


# Check the interpreter version before running the project.
def check_python_version() -> None:
    show_heading("1. PYTHON VERSION VERIFICATION")

    write_message(f"Python version: {sys.version.split()[0]}")

    write_message(f"Python executable: {sys.executable}")

    record_result(
        "Python 3.12 or 3.13 environment", sys.version_info[:2] in {(3, 12), (3, 13)}
    )


# Check that a required file is present and contains data.
def check_file(file_path: Path) -> bool:
    exists = file_path.is_file() and file_path.stat().st_size > 0

    record_result(file_path.name, exists)

    if exists:
        write_message(f"File size: {file_path.stat().st_size:,} bytes")

    return exists


# Confirm the key project files and model artifact are available.
def check_required_files() -> None:
    show_heading("2. REQUIRED FILE VERIFICATION")

    check_file(REQUIREMENTS_FILE)
    check_file(MODEL_FILE)
    check_file(PREDICTION_FILE)


# Execute a verification command and check whether it completed successfully.
def run_command(command: list[str], check_name: str) -> bool:

    try:
        result = subprocess.run(
            command,
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=300,
        )

        if result.stdout:
            write_message(result.stdout.strip())

        if result.stderr:
            write_message(result.stderr.strip())

        passed = result.returncode == 0

        record_result(check_name, passed)

        return passed

    except Exception as error:
        write_message(str(error))
        record_result(check_name, False)

        return False


# Check that the declared dependency requirements can be resolved.
def check_requirements() -> None:
    show_heading("3. REQUIREMENTS VERIFICATION")

    if not REQUIREMENTS_FILE.is_file():
        record_result("Requirements resolution", False)
        return

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "-r",
            str(REQUIREMENTS_FILE),
        ],
        "Requirements resolution",
    )


# Use pip to identify incompatible or missing installed dependencies.
def check_dependencies() -> None:
    show_heading("4. DEPENDENCY COMPATIBILITY")

    run_command([sys.executable, "-m", "pip", "check"], "Dependency compatibility")


# Check imports and report the installed library versions.
def check_library_imports() -> None:
    # Importing the dependencies checks more than their presence in the package list.
    show_heading("5. LIBRARY IMPORT VERIFICATION")

    for package_name, module_name in PACKAGES.items():
        try:
            importlib.import_module(module_name)

            package_version = version(package_name)

            write_message(f"{package_name}: {package_version}")

            record_result(f"{package_name} import", True)

        except Exception as error:
            write_message(str(error))

            record_result(f"{package_name} import", False)


# Compare installed dependency versions with the expected versions.
def check_package_versions() -> None:
    show_heading("6. PACKAGE VERSION VERIFICATION")

    for package_name, expected_version in EXPECTED_VERSIONS.items():
        try:
            installed_version = version(package_name)

            write_message(
                f"{package_name}: "
                f"Expected={expected_version}, "
                f"Installed={installed_version}"
            )

            record_result(
                f"{package_name} version", installed_version == expected_version
            )

        except Exception as error:
            write_message(str(error))

            record_result(f"{package_name} version", False)


# Run the version command for Black, MyPy, Flake8 and pytest.
def check_quality_tools() -> None:
    show_heading("7. CODE QUALITY TOOL VERIFICATION")

    for package in ("black", "mypy", "flake8", "pytest"):
        run_command(
            [sys.executable, "-m", package, "--version"], f"{package} execution"
        )


# Check whether the MySQL connector library imports successfully.
def check_mysql() -> None:
    show_heading("8. MYSQL CONNECTOR VERIFICATION")

    try:
        import mysql.connector

        write_message(f"MySQL Connector: " f"{mysql.connector.__version__}")

        record_result("MySQL Connector", True)

    except Exception as error:
        write_message(str(error))
        record_result("MySQL Connector", False)

    write_message("NOTE: MySQL server connectivity " "requires separate validation.")


# Load the saved model and check its prediction behavior.
def check_model_predictions() -> None:
    # Reload the stored model to check its compatibility with the current runtime.
    show_heading("9. MACHINE LEARNING MODEL VERIFICATION")

    try:
        import joblib
        import numpy as np
        import pandas as pd

        model = joblib.load(MODEL_FILE)

        write_message(f"Model type: {type(model).__name__}")

        write_message(f"Model size: " f"{MODEL_FILE.stat().st_size / 1_000_000:.2f} MB")

        record_result("Compressed model loading", True)

        data = pd.read_csv(PREDICTION_FILE)

        write_message(f"Test records: {len(data):,}")

        record_result("Expected test record count", len(data) == 8849)

        feature_names = list(model.feature_names_in_)

        write_message(f"Model features: {feature_names}")

        features = data[feature_names]

        predictions = np.asarray(model.predict(features), dtype=float)

        expected = data["predicted_production"].to_numpy(dtype=float)

        same_shape = predictions.shape == expected.shape

        record_result("Prediction shape consistency", same_shape)

        if not same_shape:
            raise ValueError("Prediction shape mismatch")

        finite_values = bool(
            np.isfinite(predictions).all() and np.isfinite(expected).all()
        )

        record_result("Finite prediction values", finite_values)

        maximum_difference = float(np.max(np.abs(predictions - expected)))

        write_message(f"Maximum prediction difference: " f"{maximum_difference:.12f}")

        consistent = bool(np.allclose(predictions, expected, rtol=0, atol=0.001))

        record_result("Local prediction consistency", consistent)

    except Exception as error:
        write_message(str(error))

        record_result("Model prediction verification", False)


# Count successful and failed checks and print the environment summary.
def show_summary() -> bool:
    show_heading("10. FINAL ENVIRONMENT VALIDATION SUMMARY")

    passed = sum(RESULTS.values())
    total = len(RESULTS)
    failed = total - passed

    for name, result in RESULTS.items():
        status = "PASS" if result else "FAIL"

        write_message(f"{status}: {name}")

    write_message("\n" + "-" * 65)

    write_message(f"Total checks: {total}")
    write_message(f"Passed checks: {passed}")
    write_message(f"Failed checks: {failed}")

    if total > 0:
        percentage = passed / total * 100

        write_message(f"Success percentage: {percentage:.2f}%")

    if failed == 0 and total > 0:
        show_heading("ALL ENVIRONMENT VALIDATION CHECKS PASSED")

        return True

    show_heading("ENVIRONMENT VALIDATION FAILED")

    return False


# Write the accumulated verification messages to a report file.
def save_report() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_message(f"Completed: {datetime.now():%Y-%m-%d %H:%M:%S}")

    write_message(f"\nValidation report: {REPORT_FILE}")

    REPORT_FILE.write_text("\n".join(REPORT_LINES), encoding="utf-8")


# Run environment checks from a fresh report and save the results.
def main() -> int:
    # Clear previous results at startup so the summary reflects only this invocation.
    REPORT_LINES.clear()
    RESULTS.clear()

    show_heading("CROP PRODUCTION ENVIRONMENT VALIDATION")

    write_message(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}")

    check_python_version()
    check_required_files()
    check_requirements()
    check_dependencies()
    check_library_imports()
    check_package_versions()
    if "--dev" in sys.argv:
        check_quality_tools()
    else:
        write_message(
            "Development tools skipped (optional; install requirements-dev.txt "
            "and pass --dev)."
        )
    check_mysql()
    check_model_predictions()

    passed = show_summary()

    save_report()

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
