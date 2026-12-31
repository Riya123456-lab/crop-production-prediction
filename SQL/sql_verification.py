"""Read-only MySQL verification for the crop production project."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database_config import get_connection
from sql_operations import verify_sql_outputs

OUTPUT = Path(__file__).resolve().parent.parent / "outputs"

KEYS = ["area", "item", "year"]

NUMBERS = ["area_harvested", "yield", "production", "productivity_ratio"]

COLUMNS = KEYS + NUMBERS


# Ensure returned MySQL rows are tuples before using them in the checks.
def validate_rows(rows: list[Any]) -> list[tuple[Any, ...]]:
    # Check returned row values before comparing them with the expected analytical
    # structure.
    result: list[tuple[Any, ...]] = []

    for row in rows:
        if not isinstance(row, tuple):
            raise TypeError("Expected a tuple from the MySQL cursor.")

        result.append(row)

    return result


# Run live SQL verification and save the recorded results.
def main() -> None:
    # This is an independent read-oriented verification of the existing MySQL dataset
    # and exported results.
    messages: list[str] = []
    checks: list[bool] = []

    # Print the message and retain it for the SQL verification report.
    def note(message: str) -> None:
        print(message)
        messages.append(message)

    # Record whether the check passed so the final report can summarize the results.
    def check(name: str, passed: bool) -> None:
        checks.append(passed)
        status = "PASS" if passed else "FAIL"
        note(f"{status}: {name}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    connection = get_connection()

    try:
        cursor = connection.cursor()

        try:
            cursor.execute("SELECT DATABASE()")
            row = cursor.fetchone()

            check("Database name", row == ("crop_production_db",))

            cursor.execute("SHOW TABLES")
            tables = validate_rows(list(cursor.fetchall()))

            check("Table exists", ("crop_production",) in tables)

            cursor.execute("DESCRIBE crop_production")
            schema = validate_rows(list(cursor.fetchall()))

            note(f"Schema: {schema}")

            expected = ["varchar(255)", "varchar(255)", "int"] + ["double"] * 4

            actual_columns = [(row[0], row[1]) for row in schema]

            expected_columns = list(zip(COLUMNS, expected))

            check("Column names and types", actual_columns == expected_columns)

            check("NOT NULL constraints", all(row[2] == "NO" for row in schema))

            primary_keys = [row[0] for row in schema if row[3] == "PRI"]

            check("Composite primary key", primary_keys == KEYS)

            cursor.execute(
                "SELECT area, item, `year`, "
                "area_harvested, `yield`, "
                "production, productivity_ratio "
                "FROM crop_production"
            )

            records = validate_rows(list(cursor.fetchall()))

            data = pd.DataFrame(records, columns=COLUMNS)

        finally:
            cursor.close()

        source = pd.read_csv(OUTPUT / "cleaned_crop_data.csv")

        note(f"Database records: {len(data)}; " f"cleaned CSV records: {len(source)}")

        check("Record count", len(data) == len(source) == 44842)

        check("No missing values", not bool(data.isna().any().any()))

        check("No duplicate keys", not bool(data.duplicated(KEYS).any()))

        check(
            "No blank text",
            all(not data[column].str.strip().eq("").any() for column in KEYS[:2]),
        )

        check("Finite numeric values", bool(np.isfinite(data[NUMBERS]).all().all()))

        check("Valid harvested area", bool(data["area_harvested"].gt(0).all()))

        check("Nonnegative measurements", bool(data[NUMBERS].ge(0).all().all()))

        expected_ratio = data["production"] / data["area_harvested"]

        check(
            "Productivity ratios",
            bool(np.allclose(data["productivity_ratio"], expected_ratio)),
        )

        note(
            f"Distinct areas: {data['area'].nunique()}; "
            f"crops: {data['item'].nunique()}"
        )

        note(f"Years: {data['year'].min()} " f"to {data['year'].max()}")

        zero = int(data["production"].eq(0).sum())

        calculated = data["productivity_ratio"] * 1000

        difference = (calculated - data["yield"]).abs()

        nonzero_yield_discrepancy = (difference > 0.05 * data["yield"].abs()) & data[
            "yield"
        ].ne(0)

        zero_yield_discrepancy = data["yield"].eq(0) & difference.gt(0)

        flagged = int((nonzero_yield_discrepancy | zero_yield_discrepancy).sum())

        note(f"Zero production: {zero}; " f"yield discrepancies: {flagged}")

        check("Zero production retained", zero == 16)

        check("Yield discrepancies retained", flagged == 423)

        # Verify existing analytical reports and CSV values.
        try:
            verify_sql_outputs(source, connection, "crop_production", OUTPUT)

        except Exception as error:
            note(f"Report verification error: {error}")

            check("Existing SQL/EDA reports and database integrity", False)

        else:
            check("Existing SQL/EDA reports and database integrity", True)

    except Exception as error:
        note(f"Verification error: {error}")
        check("Verification completed", False)

    finally:
        connection.close()

        note(f"{sum(checks)}/{len(checks)} " "check groups passed")

        if checks and all(checks):
            note("ALL INDEPENDENT CHECKS PASSED")
        else:
            note("CHECKS FAILED")

        path = OUTPUT / "mysql_independent_verification.txt"

        path.write_text("\n".join(messages) + "\n", encoding="utf-8")

        print(f"Report: {path}")

    if not checks or not all(checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
