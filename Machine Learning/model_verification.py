"""Consolidated verification for the crop production ML module."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import model_building as ml

BASE_DIR = Path(__file__).resolve().parent.parent
ML_FOLDER = BASE_DIR / "Machine Learning"
OUTPUT_FOLDER = BASE_DIR / "outputs"
REPORT_FILE = OUTPUT_FOLDER / "model_verification_report.txt"

FEATURES = ["area", "item", "year", "area_harvested", "yield"]
METRICS = ["r2_score", "mae", "mse", "rmse"]

RESULTS: list[tuple[str, str, str]] = []


# Stop a verification check as soon as its required condition fails.
def require(condition, message):
    if not condition:
        raise AssertionError(message)


# Record the outcome of each validation check.
def run_check(name, function):
    print(f"\nChecking: {name}")

    try:
        function()
        RESULTS.append((name, "PASS", ""))
        print(f"PASS: {name}")

    except Exception as error:
        RESULTS.append((name, "FAIL", str(error)))
        print(f"FAIL: {name}")
        print(error)


# Execute a verification command and check whether it completed successfully.
def run_command(arguments):
    result = subprocess.run(arguments, cwd=BASE_DIR, check=False)

    require(
        result.returncode == 0, f"Command failed with exit code {result.returncode}"
    )


# Load a required model output table for comparison.
def read_output(file_name):
    path = OUTPUT_FOLDER / file_name

    require(path.is_file(), f"Missing file: {path}")

    data = pd.read_csv(path)

    require(not data.empty, f"Empty file: {file_name}")

    return data


# Compile the model scripts to catch Python syntax problems.
def verify_syntax():
    for file_name in [
        "model_building.py",
        "model_dry_run.py",
        "model_unittest.py",
        "model_verification.py",
    ]:
        run_command([sys.executable, "-m", "py_compile", str(ML_FOLDER / file_name)])


# Check that the analytical records are suitable for model training.
def verify_dataset():
    data = read_output("analytical_crop_data.csv")

    ml.validate_analytical_data(data)

    require(len(data) == 44242, "Incorrect record count")
    require(data["area"].nunique() == 199, "Incorrect area count")

    print(f"Analytical records: {len(data):,}")
    print(f"Geographical areas: {data['area'].nunique()}")


# Read the MySQL dataset and check its agreement with the analytical file.
def verify_mysql():
    data = ml.load_mysql_data()

    ml.verify_source_data(data)

    require(len(data) == 44242, "Incorrect MySQL record count")


# Confirm that each required model report is available.
def verify_output_files():
    files = [
        "model_results.csv",
        "model_validation_results.csv",
        "model_test_results.csv",
        "model_predictions.csv",
        "model_baseline_comparison.csv",
        "model_audit.csv",
    ]

    for file_name in files:
        read_output(file_name)
        print(f"Available: {file_name}")


# Check the audit structure and the recorded analytical counts.
def verify_audit():
    audit = read_output("model_audit.csv")

    require(
        {"check", "value", "status"}.issubset(audit.columns), "Invalid audit columns"
    )

    require(audit["check"].is_unique, "Duplicate audit checks")
    require(audit["status"].eq("PASS").all(), "Audit failure found")

    values = audit.set_index("check")["value"]

    expected_checks = {
        "input_records",
        "training_records",
        "validation_records",
        "test_records",
        "split_disjoint",
        "features",
        "saved_model_reload",
    }

    require(expected_checks.issubset(values.index), "Required audit checks are missing")

    require(int(values["input_records"]) == 44242, "Incorrect audit input count")

    require(
        str(values["split_disjoint"]).lower() == "true",
        "Audit reports overlapping splits",
    )

    print(audit.to_string(index=False))


# Check that the recorded data splits account for the full analytical dataset.
def verify_data_split():
    # Rebuild the partitions using the original split sizes and seed, then compare
    # their counts with the saved audit.
    data = read_output("analytical_crop_data.csv")
    audit = read_output("model_audit.csv")

    values = audit.set_index("check")["value"]

    x_data = data[FEATURES]
    y_data = data["production"]

    parts = ml.split_train_validation_test(
        x_data=x_data,
        y_data=y_data,
        test_size=0.20,
        validation_size=0.20,
        random_state=42,
    )

    x_train, x_validation, x_test = parts[:3]

    train_indices = set(x_train.index)
    validation_indices = set(x_validation.index)
    test_indices = set(x_test.index)

    require(
        not train_indices.intersection(validation_indices),
        "Training and validation overlap",
    )

    require(not train_indices.intersection(test_indices), "Training and test overlap")

    require(
        not validation_indices.intersection(test_indices), "Validation and test overlap"
    )

    require(
        len(train_indices | validation_indices | test_indices) == len(data),
        "Split record count mismatch",
    )

    for name, part in [
        ("training_records", x_train),
        ("validation_records", x_validation),
        ("test_records", x_test),
    ]:
        require(len(part) == int(values[name]), f"Audit mismatch: {name}")

    print(f"Training records: {len(x_train):,}")
    print(f"Validation records: {len(x_validation):,}")
    print(f"Test records: {len(x_test):,}")


# Confirm the recorded model features exclude the target-derived ratio.
def verify_features():
    # Check the recorded feature list for target-derived columns before interpreting
    # the model results.
    audit = read_output("model_audit.csv")
    values = audit.set_index("check")["value"]

    features = [value.strip() for value in str(values["features"]).split(",")]

    require(features == FEATURES, "Incorrect feature columns")
    require("production" not in features, "Target leakage")
    require("productivity_ratio" not in features, "Ratio leakage")

    print(f"Selected features: {features}")


# Check that the required regression metrics are present and finite.
def verify_metric_table(data):
    require(set(METRICS).issubset(data.columns), "Missing regression metrics")

    require(
        np.isfinite(data[METRICS].to_numpy(dtype=float)).all(),
        "Nonfinite regression metrics",
    )

    require(data["r2_score"].le(1.0).all(), "Invalid R2 score")

    require(data[["mae", "mse", "rmse"]].ge(0).all().all(), "Negative error metrics")

    np.testing.assert_allclose(data["rmse"], np.sqrt(data["mse"]), rtol=1e-8)


# Check the validation report contains the expected candidate models.
def verify_model_comparison():
    results = read_output("model_validation_results.csv")

    expected_models = {"Linear Regression", "Decision Tree", "Random Forest"}

    require(
        len(results) == 3 and set(results["model_name"]) == expected_models,
        "Incorrect model comparison",
    )

    verify_metric_table(results)

    print(results.to_string(index=False))


# Check that the model selected for testing agrees with the validation results.
def verify_best_model():
    validation = read_output("model_validation_results.csv")
    test = read_output("model_test_results.csv")

    require(len(test) == 1, "Expected one final test result")

    best_model = validation.loc[validation["r2_score"].idxmax(), "model_name"]

    require(test.iloc[0]["model_name"] == best_model, "Incorrect model selection")

    print(f"Selected model: {best_model}")


# Recalculate regression metrics independently from actual and predicted values.
def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)

    return np.array(
        [
            r2_score(actual, predicted),
            mean_absolute_error(actual, predicted),
            mse,
            np.sqrt(mse),
        ]
    )


# Compare the saved prediction rows with the source analytical records.
def verify_predictions():
    # Validate the saved prediction rows before independently recalculating test
    # metrics.
    predictions = read_output("model_predictions.csv")
    source = read_output("analytical_crop_data.csv")
    audit = read_output("model_audit.csv")

    values = audit.set_index("check")["value"]

    required = FEATURES + [
        "actual_production",
        "predicted_production",
        "prediction_error",
    ]

    require(set(required).issubset(predictions.columns), "Missing prediction columns")

    require(
        len(predictions) == int(values["test_records"]), "Incorrect prediction count"
    )

    keys = ["area", "item", "year"]

    require(not predictions.duplicated(keys).any(), "Duplicate prediction records")

    merged = predictions.merge(
        source[FEATURES + ["production"]],
        on=keys,
        how="left",
        suffixes=("", "_source"),
        validate="one_to_one",
    )

    require(
        merged["production"].notna().all(),
        "Prediction records missing from source data",
    )

    for column in ["area_harvested", "yield"]:
        np.testing.assert_allclose(
            merged[column], merged[f"{column}_source"], rtol=1e-10, atol=1e-8
        )

    np.testing.assert_allclose(
        merged["actual_production"], merged["production"], rtol=1e-10, atol=1e-8
    )

    np.testing.assert_allclose(
        predictions["prediction_error"],
        predictions["actual_production"] - predictions["predicted_production"],
        rtol=1e-8,
        atol=1e-6,
    )

    print(f"Prediction records: {len(predictions):,}")


# Recompute the test scores from the exported predictions.
def verify_test_metrics():
    predictions = read_output("model_predictions.csv")
    results = read_output("model_test_results.csv")

    require(len(results) == 1, "Invalid final test table")

    verify_metric_table(results)

    calculated = calculate_metrics(
        predictions["actual_production"], predictions["predicted_production"]
    )

    recorded = results[METRICS].iloc[0].to_numpy(dtype=float)

    np.testing.assert_allclose(calculated, recorded, rtol=1e-8, atol=1e-8)

    print(results.to_string(index=False))


# Check the production formula estimates and their reported metrics.
def verify_baseline():
    # Reconstruct the area-times-yield estimate on the same test observations as the
    # selected model.
    predictions = read_output("model_predictions.csv")
    comparison = read_output("model_baseline_comparison.csv")
    test = read_output("model_test_results.csv")

    verify_metric_table(comparison)

    require(
        len(comparison) == 2 and comparison["model_name"].is_unique,
        "Invalid baseline comparison",
    )

    comparison = comparison.set_index("model_name")

    selected_model = test.iloc[0]["model_name"]

    formula = predictions["area_harvested"] * predictions["yield"] / 1000

    calculated = calculate_metrics(predictions["actual_production"], formula)

    recorded = comparison.loc["Production Formula Baseline", METRICS].to_numpy(
        dtype=float
    )

    np.testing.assert_allclose(calculated, recorded, rtol=1e-8, atol=1e-8)

    np.testing.assert_allclose(
        comparison.loc[selected_model, METRICS].to_numpy(dtype=float),
        test[METRICS].iloc[0].to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-8,
    )

    print(comparison.to_string())


# Load the saved pipeline and verify its predictions against the exported results.
def verify_saved_model():
    # Reload the stored pipeline to check that it reproduces the recorded test
    # predictions.
    audit = read_output("model_audit.csv")
    predictions = read_output("model_predictions.csv")
    test = read_output("model_test_results.csv")

    values = audit.set_index("check")["value"]

    model_name = str(test.iloc[0]["model_name"])
    file_name = model_name.lower().replace(" ", "_") + "_model.pkl"

    require(
        str(values["saved_model_reload"]) == file_name, "Saved model audit mismatch"
    )

    model_path = OUTPUT_FOLDER / "models" / file_name

    require(model_path.is_file(), "Saved model is missing")

    model = joblib.load(model_path)

    require(list(model.feature_names_in_) == FEATURES, "Saved model feature mismatch")

    restored_predictions = model.predict(predictions[FEATURES])

    np.testing.assert_allclose(
        restored_predictions, predictions["predicted_production"], rtol=1e-8, atol=1e-6
    )

    print(f"Verified model: {model_path.name}")


# Execute the model dry run using its controlled sample data.
def verify_dry_run():
    run_command([sys.executable, str(ML_FOLDER / "model_dry_run.py")])


# Run the model test suite and check its exit status.
def verify_unit_tests():
    run_command(
        [sys.executable, "-m", "pytest", str(ML_FOLDER / "model_unittest.py"), "-v"]
    )


# Apply and check formatting for the model-building script.
def verify_black():
    run_command(["py", "-3.13", "-m", "black", str(ML_FOLDER / "model_building.py")])

    run_command(
        ["py", "-3.13", "-m", "black", "--check", str(ML_FOLDER / "model_building.py")]
    )


# Run the static type checks on the model-building script.
def verify_mypy():
    run_command([sys.executable, "-m", "mypy", str(ML_FOLDER / "model_building.py")])


# Check the model-building script for lint issues.
def verify_flake8():
    run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            str(ML_FOLDER / "model_building.py"),
            "--max-line-length=88",
            "--extend-ignore=E203",
        ]
    )


# Summarize pass and fail results and write the model verification report.
def save_report():
    total = len(RESULTS)
    passed = sum(status == "PASS" for _, status, _ in RESULTS)
    failed = total - passed

    lines = ["=" * 70, "FINAL MACHINE LEARNING VALIDATION SUMMARY", "=" * 70, ""]

    for name, status, error in RESULTS:
        lines.append(f"{name}: {status}")

        if error:
            lines.append(f"    Error: {error}")

    lines.extend(
        [
            "",
            "=" * 70,
            f"Total checks: {total}",
            f"Passed checks: {passed}",
            f"Failed checks: {failed}",
            f"Success percentage: {passed / total * 100:.2f}%",
            "=" * 70,
            (
                "ALL MACHINE LEARNING VERIFICATION CHECKS PASSED"
                if failed == 0
                else "MACHINE LEARNING VERIFICATION REQUIRES CORRECTIONS"
            ),
            f"Completed: {datetime.now():%Y-%m-%d %H:%M:%S}",
        ]
    )

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    report = "\n".join(lines)

    REPORT_FILE.write_text(report, encoding="utf-8")

    print("\n" + report)
    print(f"\nVerification report: {REPORT_FILE}")

    return failed


# Choose which validation checks to run and produce the model verification report.
def main():
    import argparse

    parser = argparse.ArgumentParser(description="Verify the bundled crop model")
    parser.add_argument("--mysql", action="store_true", help="Also verify live MySQL")
    parser.add_argument("--dev", action="store_true", help="Also run developer checks")
    args = parser.parse_args()
    RESULTS.clear()

    checks = [
        ("Python syntax", verify_syntax),
        ("Analytical dataset", verify_dataset),
        ("Required output files", verify_output_files),
        ("Model audit", verify_audit),
        ("Data split separation", verify_data_split),
        ("Feature selection", verify_features),
        ("Three-model comparison", verify_model_comparison),
        ("Best model selection", verify_best_model),
        ("Prediction records", verify_predictions),
        ("Final test metrics", verify_test_metrics),
        ("Mathematical baseline", verify_baseline),
        ("Saved model reload", verify_saved_model),
    ]

    if args.mysql:
        checks.append(("MySQL and CSV consistency", verify_mysql))
    else:
        print("Live MySQL verification skipped; pass --mysql after setup.")
    if args.dev:
        checks.extend(
            [
                ("Black formatting", verify_black),
                ("MyPy type checking", verify_mypy),
                ("Flake8 code quality", verify_flake8),
                ("Final dry-run tests", verify_dry_run),
                ("Final unit tests", verify_unit_tests),
            ]
        )

    for name, function in checks:
        run_check(name, function)

    failed = save_report()

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
