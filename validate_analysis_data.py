"""Automated validation of the analytical data module."""

import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"

SOURCE_FILE = OUTPUT_FOLDER / "cleaned_crop_data.csv"
ANALYSIS_FILE = OUTPUT_FOLDER / "analytical_crop_data.csv"
AUDIT_FILE = OUTPUT_FOLDER / "analytical_data_audit.csv"
REPORT_FILE = OUTPUT_FOLDER / "analysis_validation_report.txt"

PYTHON_FILES = ["analysis_data.py", "analysis_data_unittest.py"]

EXPECTED_AUDIT = {
    "original_records": 44842,
    "original_geographical_areas": 200,
    "china_aggregate_records_excluded": 600,
    "geographical_names_corrected": 275,
    "analytical_records": 44242,
    "analytical_geographical_areas": 199,
    "analytical_columns": 7,
    "missing_values": 0,
    "duplicate_records": 0,
    "remaining_china_aggregate_records": 0,
    "zero_production_records": 16,
}


# Print the message and keep the same text for the final report.
def show_message(message: str, messages: list[str]) -> None:
    print(message)
    messages.append(message)


# Stop when a required check fails.
def check_result(condition: bool, name: str, messages: list[str]) -> None:
    if not condition:
        show_message(f"FAIL: {name}", messages)
        raise RuntimeError(name)

    show_message(f"PASS: {name}", messages)


# Calculate a checksum to verify that protected source data stays unchanged.
def get_file_hash(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


# Record the outcome of each validation check.
def run_check(name: str, arguments: list[str], messages: list[str]) -> None:
    show_message(f"\n{name}", messages)
    show_message("-" * 60, messages)

    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        env=get_environment(),
    )

    if result.stdout:
        show_message(result.stdout.strip(), messages)

    if result.stderr:
        show_message(result.stderr.strip(), messages)

    check_result(result.returncode == 0, name, messages)


# Prepare the child process environment for consistent validation output.
def get_environment() -> dict[str, str]:
    import os

    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"

    return environment


# Check that every required file exists and is not empty.
def verify_files(files: list[Path], messages: list[str]) -> None:
    for file_path in files:
        check_result(file_path.is_file(), f"File exists: {file_path.name}", messages)

        check_result(
            file_path.stat().st_size > 0,
            f"File is not empty: {file_path.name}",
            messages,
        )


# Check the audit structure and the recorded analytical counts.
def verify_audit(messages: list[str]) -> None:
    audit = pd.read_csv(AUDIT_FILE)

    check_result(
        list(audit.columns) == ["metric", "value"], "Correct audit columns", messages
    )

    check_result(
        not bool(audit["metric"].duplicated().any()),
        "No duplicate audit metrics",
        messages,
    )

    values = audit.set_index("metric")["value"]

    for metric, expected in EXPECTED_AUDIT.items():
        check_result(metric in values.index, f"Audit metric exists: {metric}", messages)

        actual = values.loc[metric]

        check_result(
            bool(actual == expected),
            f"{metric}: expected {expected}, actual {actual}",
            messages,
        )


# Inspect the final analytical CSV independently of the cleaning pipeline.
def verify_analytical_data(messages: list[str]) -> None:
    # Check the exported analytical records independently of the cleaning function's
    # internal audit.
    data = pd.read_csv(ANALYSIS_FILE)

    expected_columns = [
        "area",
        "item",
        "year",
        "area_harvested",
        "yield",
        "production",
        "productivity_ratio",
    ]

    check_result(
        list(data.columns) == expected_columns, "Correct analytical columns", messages
    )

    check_result(len(data) == 44242, "44,242 analytical records", messages)

    check_result(data["area"].nunique() == 199, "199 geographical areas", messages)

    check_result(not bool(data.isna().any().any()), "No missing values", messages)

    check_result(not bool(data.duplicated().any()), "No duplicate records", messages)

    check_result(
        not bool(data.duplicated(["area", "item", "year"]).any()),
        "No duplicate geographical crop-year keys",
        messages,
    )

    check_result(
        not bool(data["area"].eq("China").any()), "No China aggregate records", messages
    )

    check_result(
        int(data["production"].eq(0).sum()) == 16,
        "All 16 zero-production records retained",
        messages,
    )

    check_result(
        bool(data["area_harvested"].gt(0).all()),
        "All harvested areas are positive",
        messages,
    )

    check_result(
        bool(data["production"].ge(0).all()),
        "All production values are nonnegative",
        messages,
    )

    check_result(
        bool(data["yield"].ge(0).all()), "All yield values are nonnegative", messages
    )

    check_result(
        not bool(data["area"].str.contains("\ufffd", regex=False, na=False).any()),
        "No unresolved geographical encoding errors",
        messages,
    )


# Write the accumulated verification messages to a report file.
def save_report(messages: list[str]) -> None:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text("\n".join(messages) + "\n", encoding="utf-8")

    print(f"\nValidation report: {REPORT_FILE}")


# Validate the data preparation script, outputs and preservation of the cleaned source.
def main() -> None:
    # Capture the cleaned dataset hash before validation so an unintended rewrite can
    # be detected.
    messages: list[str] = []
    success = False
    original_hash: str | None = None

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    show_message("=" * 60, messages)
    show_message("ANALYTICAL DATA MODULE VALIDATION", messages)
    show_message("=" * 60, messages)

    show_message(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}", messages)

    try:
        show_message("\n1. INPUT FILE VERIFICATION", messages)

        verify_files(
            [
                SOURCE_FILE,
                BASE_DIR / "analysis_data.py",
                BASE_DIR / "analysis_data_unittest.py",
            ],
            messages,
        )

        original_hash = get_file_hash(SOURCE_FILE)

        run_check(
            "2. PYTHON SYNTAX VALIDATION", ["-m", "py_compile", *PYTHON_FILES], messages
        )

        run_check("3. BLACK FORMATTING", ["-m", "black", *PYTHON_FILES], messages)

        run_check("4. MYPY VALIDATION", ["-m", "mypy", *PYTHON_FILES], messages)

        run_check(
            "5. FLAKE8 VALIDATION",
            [
                "-m",
                "flake8",
                *PYTHON_FILES,
                "--max-line-length=88",
                "--extend-ignore=E203",
            ],
            messages,
        )

        run_check(
            "6. UNIT AND EDGE-CASE TESTING",
            ["-m", "pytest", "analysis_data_unittest.py", "-v"],
            messages,
        )

        run_check("7. ACTUAL EXECUTION", ["analysis_data.py"], messages)

        show_message("\n8. OUTPUT FILE VERIFICATION", messages)

        verify_files([ANALYSIS_FILE, AUDIT_FILE], messages)

        show_message("\n9. ANALYTICAL AUDIT VERIFICATION", messages)

        verify_audit(messages)

        show_message("\n10. INDEPENDENT CSV VERIFICATION", messages)

        verify_analytical_data(messages)

        success = True

    except Exception as error:
        show_message(f"\nValidation error: {error}", messages)

    finally:
        show_message("\n11. ORIGINAL DATA PRESERVATION", messages)

        if original_hash is not None:
            try:
                check_result(
                    original_hash == get_file_hash(SOURCE_FILE),
                    "Original cleaned dataset unchanged",
                    messages,
                )
            except Exception as error:
                success = False
                show_message(str(error), messages)
        else:
            success = False
            show_message("Original dataset preservation not verified", messages)

        show_message("\n" + "=" * 60, messages)

        if success:
            show_message("ALL ANALYTICAL DATA VALIDATION CHECKS PASSED", messages)
        else:
            show_message("ANALYTICAL DATA VALIDATION FAILED", messages)

        show_message("=" * 60, messages)

        show_message(f"Completed: {datetime.now():%Y-%m-%d %H:%M:%S}", messages)

        save_report(messages)

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
