"""
sql_dry_run.py

Small dry run for sql_operations.py.

This file uses five fake crop records where the expected
SQL results can be calculated manually.
"""

from tempfile import TemporaryDirectory
from uuid import uuid4

from mysql.connector import IntegrityError
from mysql.connector.abstracts import MySQLConnectionAbstract

from database_config import get_connection
from pathlib import Path

import pandas as pd

from sql_operations import (
    create_indexes,
    get_grouped_summary,
    get_total_records,
    get_yearly_summary,
    rename_result_column,
    run_query,
    save_dataset,
    save_query_result,
)

TEST_TABLE = "crop_test_" + uuid4().hex


def create_dummy_data() -> pd.DataFrame:
    """Create five simple crop records for testing."""

    # Five known rows make it possible to calculate the SQL grouping results by hand.
    dummy_data = pd.DataFrame(
        {
            "area": ["Region A", "Region A", "Region B", "Region B", "Region C"],
            "item": ["Wheat", "Rice", "Wheat", "Rice", "Wheat"],
            "year": [2020, 2020, 2021, 2021, 2021],
            "area_harvested": [10.0, 20.0, 30.0, 40.0, 50.0],
            "yield": [100.0, 200.0, 300.0, 400.0, 500.0],
            "production": [10.0, 20.0, 30.0, 40.0, 50.0],
            "productivity_ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )

    return dummy_data


def check_value(actual_value: object, expected_value: object, test_name: str) -> None:
    """Compare an actual value with the expected value."""

    assert actual_value == expected_value, (
        f"{test_name} failed: "
        f"expected {expected_value}, "
        f"but received {actual_value}"
    )

    print(f"PASS: {test_name}")


def test_total_records(connection: MySQLConnectionAbstract) -> None:
    """Check the number of records in the table."""

    result = get_total_records(connection=connection, table_name=TEST_TABLE)

    actual_records = int(str(result.loc[0, "total_records"]))

    # We manually created exactly five rows.
    expected_records = 5

    check_value(actual_records, expected_records, "Total records")


def test_crop_production(connection: MySQLConnectionAbstract) -> None:
    """Check grouped production totals."""

    result = get_grouped_summary(
        connection=connection,
        table_name=TEST_TABLE,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        top_n=10,
        descending=True,
    )

    wheat_value = float(
        str(result.loc[result["item"] == "Wheat", "summary_value"].iloc[0])
    )

    rice_value = float(
        str(result.loc[result["item"] == "Rice", "summary_value"].iloc[0])
    )

    # Wheat = 10 + 30 + 50 = 90.
    check_value(wheat_value, 90.0, "Wheat total production")

    # Rice = 20 + 40 = 60.
    check_value(rice_value, 60.0, "Rice total production")


def test_average_production(connection: MySQLConnectionAbstract) -> None:
    """Check grouped average production."""

    result = get_grouped_summary(
        connection=connection,
        table_name=TEST_TABLE,
        group_column="item",
        value_column="production",
        aggregation="AVG",
        top_n=10,
        descending=True,
    )

    wheat_value = float(
        str(result.loc[result["item"] == "Wheat", "summary_value"].iloc[0])
    )

    rice_value = float(
        str(result.loc[result["item"] == "Rice", "summary_value"].iloc[0])
    )

    # Wheat average = (10 + 30 + 50) / 3 = 30.
    check_value(wheat_value, 30.0, "Wheat average production")

    # Rice average = (20 + 40) / 2 = 30.
    check_value(rice_value, 30.0, "Rice average production")


def test_yearly_production(connection: MySQLConnectionAbstract) -> None:
    """Check production totals for each year."""

    result = get_yearly_summary(
        connection=connection,
        table_name=TEST_TABLE,
        year_column="year",
        value_column="production",
        aggregation="SUM",
    )

    year_2020 = float(str(result.loc[result["year"] == 2020, "summary_value"].iloc[0]))

    year_2021 = float(str(result.loc[result["year"] == 2021, "summary_value"].iloc[0]))

    # 2020 = 10 + 20 = 30.
    check_value(year_2020, 30.0, "2020 total production")

    # 2021 = 30 + 40 + 50 = 120.
    check_value(year_2021, 120.0, "2021 total production")


def test_parameterized_query(connection: MySQLConnectionAbstract) -> None:
    """Check SQL query parameters."""

    # Pass the year as a bound value instead of inserting it into the SQL text.
    query = f"""
    SELECT
        item,
        production
    FROM `{TEST_TABLE}`
    WHERE `year` = %s
    ORDER BY production;
    """

    result = run_query(connection=connection, query=query, parameters=(2020,))

    check_value(len(result), 2, "Parameterized query row count")

    check_value(
        float(result["production"].sum()), 30.0, "Parameterized query production"
    )


def test_rename_column(connection: MySQLConnectionAbstract) -> None:
    """Check query-result column renaming."""

    result = get_grouped_summary(
        connection=connection,
        table_name=TEST_TABLE,
        group_column="item",
        value_column="production",
        aggregation="SUM",
    )

    renamed_result = rename_result_column(
        data=result, old_column="summary_value", new_column="total_production"
    )

    assert "total_production" in renamed_result.columns

    assert "summary_value" not in renamed_result.columns

    print("PASS: Rename result column")


def test_save_query_result(
    connection: MySQLConnectionAbstract, output_folder: Path
) -> None:
    """Check saving a SQL result to CSV."""

    result = get_total_records(connection=connection, table_name=TEST_TABLE)

    output_path = save_query_result(
        data=result, file_name="dry_run_result.csv", output_folder=output_folder
    )

    assert output_path.exists()

    saved_data = pd.read_csv(output_path)

    check_value(int(str(saved_data.loc[0, "total_records"])), 5, "Saved query result")

    print(f"Dry-run file saved: {output_path}")


def test_invalid_aggregation(connection: MySQLConnectionAbstract) -> None:
    """Check that an invalid aggregation is rejected."""

    try:
        get_grouped_summary(
            connection=connection,
            table_name=TEST_TABLE,
            group_column="item",
            value_column="production",
            aggregation="INVALID",  # type: ignore[arg-type]
        )

    except ValueError:
        print("PASS: Invalid aggregation rejected")

    else:
        raise AssertionError("Invalid aggregation should " "raise ValueError.")


# Check that the MySQL table uses the expected schema and keys.
def test_mysql_schema(connection: MySQLConnectionAbstract) -> None:
    # Check the column names and types, then exercise index creation on the isolated
    # test table.
    result = run_query(connection, f"SHOW COLUMNS FROM `{TEST_TABLE}`")
    check_value(
        result["Field"].tolist(), create_dummy_data().columns.tolist(), "Column names"
    )
    check_value(
        result["Type"].tolist(),
        ["varchar(255)", "varchar(255)", "int", "double", "double", "double", "double"],
        "Column types",
    )
    create_indexes(connection, TEST_TABLE)
    print("PASS: MySQL indexes")


# Check that a failed database operation leaves the existing records intact.
def test_mysql_rollback(connection: MySQLConnectionAbstract) -> None:
    # Insert a Unicode label first, then use a batch containing a duplicate key to
    # check that failure leaves no partial insert.
    data = create_dummy_data()
    extra = data.iloc[[0]].copy()
    extra.loc[:, "area"] = "Türkiye"
    save_dataset(extra, connection, TEST_TABLE, if_exists="append")
    result = run_query(
        connection, f"SELECT area FROM `{TEST_TABLE}` WHERE area = %s", ("Türkiye",)
    )
    check_value(result["area"].tolist(), ["Türkiye"], "Unicode round trip")
    new_row = data.iloc[[1]].copy()
    new_row.loc[:, "area"] = "Rollback region"
    batch = pd.concat([new_row, data.iloc[[0]]], ignore_index=True)
    try:
        save_dataset(batch, connection, TEST_TABLE, if_exists="append")
    except IntegrityError as error:
        if error.errno != 1062:
            raise
        print("PASS: Duplicate key rejected")
    else:
        raise AssertionError("Duplicate key was accepted")
    result = run_query(connection, f"SELECT COUNT(*) AS total FROM `{TEST_TABLE}`")
    check_value(int(str(result.loc[0, "total"])), 6, "Rollback preserves row count")
    result = run_query(
        connection,
        f"SELECT area FROM `{TEST_TABLE}` WHERE area = %s",
        ("Rollback region",),
    )
    check_value(len(result), 0, "Failed batch not inserted")


# Execute the controlled checks and report their results in the terminal.
def run_dry_run() -> None:
    """Run the complete SQL dry run."""

    # Run with a dedicated temporary table; the real crop_production table must remain
    # untouched.
    print("=" * 55)

    print("SQL DRY RUN")

    print("=" * 55)

    dummy_data = create_dummy_data()

    print("\nDummy dataset:")

    print(dummy_data)

    connection = get_connection()
    created = False
    try:
        with TemporaryDirectory(prefix="crop_sql_test_") as folder:
            # Fail rather than overwrite any existing table.
            save_dataset(dummy_data, connection, TEST_TABLE, if_exists="fail")
            created = True
            test_total_records(connection)
            test_crop_production(connection)
            test_average_production(connection)
            test_yearly_production(connection)
            test_parameterized_query(connection)
            test_rename_column(connection)
            test_save_query_result(connection, Path(folder))
            test_invalid_aggregation(connection)
            test_mysql_schema(connection)
            test_mysql_rollback(connection)
    finally:
        try:
            if created:
                cursor = connection.cursor()
                try:
                    cursor.execute(f"DROP TABLE `{TEST_TABLE}`")
                    print("PASS: Isolated test table removed")
                finally:
                    cursor.close()
        finally:
            connection.close()

    print("\n" + "=" * 55)

    print("ALL SQL DRY-RUN TESTS PASSED")

    print("=" * 55)


# Start the controlled dry run when this script is executed directly.
def main() -> None:
    """Start the SQL dry run."""

    run_dry_run()


# Start the dry run only when this file is run directly.
if __name__ == "__main__":
    main()
