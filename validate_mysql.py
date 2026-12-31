"""Validate the MySQL database for the Crop Production Project."""

import importlib
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np

# Keep important project paths in one place.
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"

ANALYTICAL_FILE = OUTPUT_FOLDER / "analytical_crop_data.csv"
CLEANED_FILE = OUTPUT_FOLDER / "cleaned_crop_data.csv"
REPORT_FILE = OUTPUT_FOLDER / "mysql_validation_report.txt"

DATABASE_NAME = "crop_production_db"
TABLE_NAME = "crop_production"

EXPECTED_RECORDS = 44242
EXPECTED_AREAS = 199
EXPECTED_START_YEAR = 2019
EXPECTED_END_YEAR = 2023

REQUIRED_COLUMNS = [
    "area",
    "item",
    "year",
    "area_harvested",
    "yield",
    "production",
    "productivity_ratio",
]

KEY_COLUMNS = ["area", "item", "year"]

NUMERIC_COLUMNS = ["area_harvested", "yield", "production", "productivity_ratio"]

RESULTS: list[tuple[str, bool]] = []
REPORT_LINES: list[str] = []


# Print the message and keep the same text for the final report.
def show_message(message: str) -> None:
    print(message)
    REPORT_LINES.append(message)


# Separate validation sections in the terminal and the report.
def show_heading(title: str) -> None:
    show_message("")
    show_message("=" * 70)
    show_message(title)
    show_message("=" * 70)


# Save an individual check's outcome for the final summary.
def record_result(check_name: str, passed: bool, details: str = "") -> None:
    status = "PASS" if passed else "FAIL"

    RESULTS.append((check_name, passed))
    show_message(f"{status}: {check_name}")

    if details:
        show_message(f"      {details}")


# Locate the project's MySQL configuration module.
def find_database_config() -> Path:
    files = list(BASE_DIR.rglob("database_config.py"))

    if not files:
        raise FileNotFoundError("database_config.py was not found.")

    if len(files) > 1:
        raise RuntimeError("Multiple database_config.py files were found.")

    return files[0]


# Load the configuration module so the validator can obtain a connection.
def load_database_config() -> Any:
    config_file = find_database_config()

    record_result("Database configuration file", True, str(config_file))

    sys.path.insert(0, str(config_file.parent))

    return importlib.import_module("database_config")


# Fetch SQL results while ensuring the cursor is closed.
def execute_query(connection: Any, query: str) -> list[Any]:
    cursor = connection.cursor()

    try:
        cursor.execute(query)
        return list(cursor.fetchall())
    finally:
        cursor.close()


# Confirm the MySQL connector can be imported.
def check_mysql_connector() -> None:
    show_heading("MYSQL CONNECTOR VERIFICATION")

    connector = importlib.import_module("mysql.connector")

    record_result("MySQL connector import", True, f"Version: {connector.__version__}")


# Check whether the supplied database connection is active.
def check_connection(connection: Any) -> bool:
    show_heading("MYSQL CONNECTION VERIFICATION")

    connected = connection.is_connected()

    record_result("MySQL server connection", connected)

    record_result("MySQL authentication", connected)

    return bool(connected)


# Confirm the currently selected database matches the project database.
def check_database(connection: Any) -> None:
    rows = execute_query(connection, "SELECT DATABASE()")

    database = rows[0][0]

    record_result(
        "Database name verification", database == DATABASE_NAME, f"Database: {database}"
    )


# Find the expected analytical table in the database.
def check_table(connection: Any) -> bool:
    show_heading("DATABASE TABLE VERIFICATION")

    rows = execute_query(connection, "SHOW TABLES")

    tables = [row[0] for row in rows]

    show_message(f"Available tables: {tables}")

    table_exists = TABLE_NAME in tables

    record_result(
        "Crop production table exists", table_exists, f"Expected table: {TABLE_NAME}"
    )

    return table_exists


# Compare the MySQL table's columns against the required schema.
def check_columns(connection: Any) -> bool:
    rows = execute_query(connection, f"SHOW COLUMNS FROM `{TABLE_NAME}`")

    columns = [row[0] for row in rows]

    missing_columns = set(REQUIRED_COLUMNS).difference(columns)

    show_message(f"Database columns: {columns}")

    record_result(
        "Required column verification",
        not missing_columns,
        f"Missing columns: {sorted(missing_columns)}",
    )

    return not missing_columns


# Read the analytical records from MySQL for this part of the project.
def load_mysql_data(connection: Any) -> pd.DataFrame:
    selected_columns = ", ".join(f"`{column}`" for column in REQUIRED_COLUMNS)

    query = f"SELECT {selected_columns} " f"FROM `{TABLE_NAME}`"

    rows = execute_query(connection, query)

    dataframe = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)

    return dataframe


# Check database coverage and the expected number of records.
def check_record_counts(dataframe: pd.DataFrame) -> None:
    show_heading("DATABASE RECORD VERIFICATION")

    total_records = len(dataframe)
    total_areas = dataframe["area"].nunique()

    record_result(
        "Analytical record count",
        total_records == EXPECTED_RECORDS,
        f"Actual: {total_records:,}; " f"Expected: {EXPECTED_RECORDS:,}",
    )

    record_result(
        "Geographical area count",
        total_areas == EXPECTED_AREAS,
        f"Actual: {total_areas}; " f"Expected: {EXPECTED_AREAS}",
    )


# Ensure the years are valid integers and the coverage is as expected.
def check_year_range(dataframe: pd.DataFrame) -> None:
    years = pd.to_numeric(dataframe["year"], errors="coerce")

    valid_years = (
        not years.empty
        and years.notna().all()
        and np.isfinite(years).all()
        and (years % 1 == 0).all()
    )

    record_result("Valid integer years", bool(valid_years))

    if not valid_years:
        record_result("Year range verification", False)
        return

    start_year = int(years.min())
    end_year = int(years.max())

    passed = start_year == EXPECTED_START_YEAR and end_year == EXPECTED_END_YEAR

    record_result(
        "Year range verification",
        passed,
        f"Actual: {start_year}-{end_year}; "
        f"Expected: {EXPECTED_START_YEAR}-"
        f"{EXPECTED_END_YEAR}",
    )


# Count missing cells across the loaded database records.
def check_missing_values(dataframe: pd.DataFrame) -> None:
    missing_values = int(dataframe.isna().sum().sum())

    record_result(
        "Missing value verification",
        missing_values == 0,
        f"Missing values: {missing_values}",
    )


# Check both identical rows and repeated geographical crop-year keys.
def check_duplicates(dataframe: pd.DataFrame) -> None:
    duplicate_rows = int(dataframe.duplicated().sum())

    duplicate_keys = int(dataframe.duplicated(subset=KEY_COLUMNS).sum())

    record_result(
        "Duplicate row verification",
        duplicate_rows == 0,
        f"Duplicate rows: {duplicate_rows}",
    )

    record_result(
        "Duplicate area-crop-year verification",
        duplicate_keys == 0,
        f"Duplicate keys: {duplicate_keys}",
    )


# Check whether the overlapping China total is still present.
def check_china_aggregate(dataframe: pd.DataFrame) -> None:
    area_names = dataframe["area"].astype(str).str.strip().str.casefold()

    china_records = int((area_names == "china").sum())

    record_result(
        "China aggregate exclusion",
        china_records == 0,
        f"China aggregate records: {china_records}",
    )


# Check that each numeric field contains finite values.
def check_numeric_values(dataframe: pd.DataFrame) -> None:
    show_heading("DATA INTEGRITY VERIFICATION")

    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(dataframe[column], errors="coerce")

        invalid_values = int((~np.isfinite(values)).sum())

        record_result(
            f"Valid numeric values: {column}",
            invalid_values == 0,
            f"Invalid values: {invalid_values}",
        )


# Make sure harvested area, production and yield are within valid ranges.
def check_value_ranges(dataframe: pd.DataFrame) -> None:
    area = pd.to_numeric(dataframe["area_harvested"], errors="coerce")

    production = pd.to_numeric(dataframe["production"], errors="coerce")

    crop_yield = pd.to_numeric(dataframe["yield"], errors="coerce")

    record_result(
        "Positive harvested area",
        bool((area > 0).all()),
        f"Invalid records: {int((area <= 0).sum())}",
    )

    record_result(
        "Non-negative production",
        bool((production >= 0).all()),
        f"Negative records: " f"{int((production < 0).sum())}",
    )

    record_result(
        "Non-negative yield",
        bool((crop_yield >= 0).all()),
        f"Negative records: " f"{int((crop_yield < 0).sum())}",
    )

    show_message("Zero-production records: " f"{int((production == 0).sum())}")


# Recalculate production per hectare and compare it with the stored ratio.
def check_productivity_ratio(dataframe: pd.DataFrame) -> None:
    # The ratio should be consistent with production divided by the positive harvested
    # area.
    area = pd.to_numeric(dataframe["area_harvested"], errors="coerce")

    production = pd.to_numeric(dataframe["production"], errors="coerce")

    actual_ratio = pd.to_numeric(dataframe["productivity_ratio"], errors="coerce")

    with np.errstate(divide="ignore", invalid="ignore"):
        expected_ratio = production / area

    matches = np.isclose(actual_ratio, expected_ratio, rtol=1e-6, atol=0.0001)

    mismatches = int((~matches).sum())

    record_result(
        "Productivity ratio consistency",
        mismatches == 0,
        f"Mismatched records: {mismatches}",
    )


# Normalize columns and ordering so CSV and MySQL can be compared consistently.
def prepare_comparison_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    prepared_data = dataframe[REQUIRED_COLUMNS].copy()

    prepared_data["area"] = prepared_data["area"].astype(str)

    prepared_data["item"] = prepared_data["item"].astype(str)

    prepared_data["year"] = pd.to_numeric(prepared_data["year"], errors="raise")

    for column in NUMERIC_COLUMNS:
        prepared_data[column] = pd.to_numeric(prepared_data[column], errors="raise")

    return prepared_data.sort_values(KEY_COLUMNS).reset_index(drop=True)


# Compare the stored MySQL records with the analytical CSV.
def compare_analytical_data(mysql_data: pd.DataFrame) -> None:
    # Compare the sorted analytical records, not just totals or the database row
    # count.
    show_heading("CSV AND MYSQL CONSISTENCY")

    file_exists = ANALYTICAL_FILE.is_file()

    record_result("Analytical CSV exists", file_exists, str(ANALYTICAL_FILE))

    if not file_exists:
        return

    csv_data = pd.read_csv(ANALYTICAL_FILE)

    show_message(f"Analytical CSV records: {len(csv_data):,}")

    show_message(f"MySQL records: {len(mysql_data):,}")

    missing_columns = set(REQUIRED_COLUMNS).difference(csv_data.columns)

    record_result(
        "Analytical CSV required columns",
        not missing_columns,
        f"Missing columns: {sorted(missing_columns)}",
    )

    if missing_columns:
        return

    same_count = len(csv_data) == len(mysql_data)

    record_result("CSV and MySQL record count consistency", same_count)

    if not same_count:
        record_result(
            "CSV and MySQL full data consistency", False, "Record counts are different."
        )
        return

    csv_prepared = prepare_comparison_data(csv_data)

    mysql_prepared = prepare_comparison_data(mysql_data)

    same_keys = all(
        np.array_equal(
            csv_prepared[column].to_numpy(), mysql_prepared[column].to_numpy()
        )
        for column in KEY_COLUMNS
    )

    record_result("CSV and MySQL record key consistency", same_keys)

    if not same_keys:
        record_result(
            "CSV and MySQL full data consistency",
            False,
            "Area, crop or year keys are different.",
        )
        return

    all_columns_match = True

    for column in NUMERIC_COLUMNS:
        matches = np.isclose(
            csv_prepared[column].to_numpy(dtype=float),
            mysql_prepared[column].to_numpy(dtype=float),
            rtol=1e-9,
            atol=0.0001,
        )

        mismatches = int((~matches).sum())

        if mismatches:
            all_columns_match = False

        record_result(
            f"CSV and MySQL consistency: {column}",
            mismatches == 0,
            f"Mismatched records: {mismatches}",
        )

    record_result("CSV and MySQL full data consistency", all_columns_match)


# Identify whether the database matches the expected cleaned or analytical records.
def identify_dataset(dataframe: pd.DataFrame) -> None:
    show_heading("DATASET IDENTIFICATION")

    total_records = len(dataframe)

    if total_records == EXPECTED_RECORDS:
        show_message("Record count matches the analytical dataset.")

    elif CLEANED_FILE.is_file():
        cleaned_data = pd.read_csv(CLEANED_FILE)

        if total_records == len(cleaned_data):
            show_message("Record count matches the cleaned dataset.")

            show_message(
                "The analytical dataset may not yet " "have been imported into MySQL."
            )

        else:
            show_message(
                "MySQL record count does not match " "either expected dataset."
            )

    else:
        show_message("MySQL dataset could not be identified.")

    show_message(f"Current MySQL records: {total_records:,}")


# Run the database integrity checks on the retrieved data.
def validate_database_data(dataframe: pd.DataFrame) -> None:
    record_result("Database contains records", not dataframe.empty)

    if dataframe.empty:
        return

    check_record_counts(dataframe)
    check_year_range(dataframe)
    check_missing_values(dataframe)
    check_duplicates(dataframe)
    check_china_aggregate(dataframe)
    check_numeric_values(dataframe)
    check_value_ranges(dataframe)
    check_productivity_ratio(dataframe)
    compare_analytical_data(dataframe)
    identify_dataset(dataframe)


# Summarize the MySQL validation checks and highlight any failures.
def show_final_summary() -> bool:
    show_heading("FINAL MYSQL VALIDATION SUMMARY")

    total_checks = len(RESULTS)

    passed_checks = sum(1 for _, passed in RESULTS if passed)

    failed_checks = total_checks - passed_checks

    success_percentage = passed_checks / total_checks * 100 if total_checks else 0.0

    show_message(f"Total checks: {total_checks}")
    show_message(f"Passed checks: {passed_checks}")
    show_message(f"Failed checks: {failed_checks}")

    show_message(f"Success percentage: " f"{success_percentage:.2f}%")

    if failed_checks:
        show_heading("FAILED VALIDATION CHECKS")

        for check_name, passed in RESULTS:
            if not passed:
                show_message(f"FAIL: {check_name}")

    all_passed = total_checks > 0 and failed_checks == 0

    show_message("")
    show_message("=" * 70)

    if all_passed:
        show_message("ALL MYSQL VALIDATION CHECKS PASSED")
    else:
        show_message("MYSQL VALIDATION FAILED")

    show_message("=" * 70)

    show_message(f"Completed: " f"{datetime.now():%Y-%m-%d %H:%M:%S}")

    return all_passed


# Save the MySQL validation report in the outputs folder.
def save_validation_report() -> None:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text("\n".join(REPORT_LINES) + "\n", encoding="utf-8")

    print(f"\nValidation report: {REPORT_FILE}")


# Load the database configuration, verify the live data and save the final validation
# report.
def main() -> None:
    # Keep connection cleanup and the final report available even if a validation step
    # fails.
    RESULTS.clear()
    REPORT_LINES.clear()

    connection = None

    show_heading("CROP PRODUCTION MYSQL VALIDATION")

    show_message(f"Started: " f"{datetime.now():%Y-%m-%d %H:%M:%S}")

    show_message(f"Python version: {sys.version.split()[0]}")

    try:
        check_mysql_connector()

        config = load_database_config()

        connection = config.get_connection()

        if not check_connection(connection):
            raise RuntimeError("MySQL connection is unavailable.")

        check_database(connection)

        if check_table(connection):
            if check_columns(connection):
                mysql_data = load_mysql_data(connection)

                validate_database_data(mysql_data)

    except Exception as error:
        record_result("Validation execution", False, f"{type(error).__name__}: {error}")

    finally:
        if connection is not None:
            try:
                connection.close()

                record_result("Database connection closed", True)

            except Exception as error:
                record_result("Database connection closed", False, str(error))

    all_passed = show_final_summary()

    save_validation_report()

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
