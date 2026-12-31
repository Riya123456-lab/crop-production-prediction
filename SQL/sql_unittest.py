"""
sql_unittest.py

Unit and edge-case tests for sql_operations.py.
"""

from uuid import uuid4
import os
from mysql.connector import IntegrityError, Error
from sql_operations import (
    validate_dataset,
    create_indexes,
    quote_identifier,
    get_weighted_yield,
    get_percentage_growth,
    get_yield_discrepancies,
)
from pathlib import Path

import pandas as pd
import pytest

from sql_operations import (
    create_database,
    get_grouped_summary,
    get_total_records,
    get_yearly_summary,
    load_dataset,
    process_query_result,
    rename_result_column,
    run_and_save_query,
    run_query,
    save_dataset,
    save_query_result,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small crop dataset for testing."""

    # Use five predictable records; expected group totals and counts do not depend on
    # the full dataset.
    return pd.DataFrame(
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


# Open a test connection only when live MySQL testing is explicitly enabled.
@pytest.fixture(scope="session")
def mysql_connection():
    if os.getenv("RUN_MYSQL_TESTS") != "1":
        pytest.skip(
            "Live MySQL tests require RUN_MYSQL_TESTS=1 and "
            "configured MySQL credentials."
        )
    if "MYSQL_PASSWORD" not in os.environ:
        pytest.fail("Set MYSQL_PASSWORD before running live MySQL tests.")
    connection = create_database()
    try:
        yield connection
    finally:
        connection.close()


# Use a separate table name so live tests do not overwrite the project table.
@pytest.fixture
def test_table() -> str:
    return "crop_test_" + uuid4().hex


# Create and populate the temporary MySQL test table for later checks.
@pytest.fixture
def test_connection(mysql_connection, test_table, sample_data):
    save_dataset(sample_data, mysql_connection, test_table, if_exists="fail")
    try:
        yield mysql_connection
    finally:
        mysql_connection.rollback()
        cursor = mysql_connection.cursor()
        try:
            cursor.execute(f"DROP TABLE {quote_identifier(test_table)}")
        finally:
            cursor.close()


# Reuse the test connection after the sample table has been populated.
@pytest.fixture
def populated_connection(test_connection):
    return test_connection


def test_load_dataset(tmp_path: Path, sample_data: pd.DataFrame) -> None:
    """Check loading a CSV file."""

    file_path = tmp_path / "test_data.csv"

    sample_data.to_csv(file_path, index=False)

    loaded_data = load_dataset(file_path)

    assert len(loaded_data) == 5
    assert list(loaded_data.columns) == list(sample_data.columns)


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    """Check that a missing CSV raises an error."""

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_dataset(missing_file)


def test_save_dataset(test_table: str, test_connection, sample_data) -> None:
    """Check saving data into a database table."""

    save_dataset(data=sample_data, connection=test_connection, table_name=test_table)

    result = run_query(test_connection, f"SELECT * FROM {test_table};")

    assert len(result) == 5


def test_save_dataset_without_index(
    test_table: str, test_connection, sample_data
) -> None:
    """Check that the dataframe index is excluded."""

    save_dataset(
        data=sample_data,
        connection=test_connection,
        table_name=test_table,
        keep_index=False,
    )

    result = run_query(test_connection, f"SELECT * FROM {test_table};")

    assert "index" not in result.columns


def test_save_dataset_replace(test_table: str, test_connection, sample_data) -> None:
    """Check replacing an existing SQL table."""

    # Exercise replacement separately from append so old records cannot be counted
    # twice.
    save_dataset(sample_data, test_connection, test_table)

    smaller_data = sample_data.iloc[:2].copy()

    save_dataset(smaller_data, test_connection, test_table, if_exists="replace")

    result = run_query(test_connection, f"SELECT * FROM {test_table};")

    assert len(result) == 2


def test_save_dataset_append(test_table: str, test_connection, sample_data) -> None:
    """Check appending data to an existing table."""

    first_part = sample_data.iloc[:2].copy()

    second_part = sample_data.iloc[2:].copy()

    save_dataset(first_part, test_connection, test_table)

    save_dataset(second_part, test_connection, test_table, if_exists="append")

    result = run_query(test_connection, f"SELECT * FROM {test_table};")

    assert len(result) == 5


def test_run_query(test_table: str, populated_connection) -> None:
    """Check running a basic SQL query."""

    result = run_query(
        populated_connection,
        f"""
        SELECT item, production
        FROM {test_table}
        WHERE item = 'Wheat';
        """,
    )

    assert len(result) == 3
    assert set(result["item"]) == {"Wheat"}


def test_run_query_with_parameters(test_table: str, populated_connection) -> None:
    """Check query parameters."""

    # Pass query values through the connector's parameter binding.
    result = run_query(
        connection=populated_connection,
        query=f"""
        SELECT *
        FROM {test_table}
        WHERE year = %s;
        """,
        parameters=(2020,),
    )

    assert len(result) == 2


def test_run_query_invalid_sql(test_table: str, populated_connection) -> None:
    """Check that invalid SQL raises an error."""

    with pytest.raises(Error):
        run_query(populated_connection, f"SELECT * FROM {test_table}_missing;")


def test_save_query_result(tmp_path: Path) -> None:
    """Check saving a query result as CSV."""

    result_data = pd.DataFrame({"value": [10, 20, 30]})

    output_path = save_query_result(
        data=result_data, file_name="result.csv", output_folder=tmp_path
    )

    assert output_path.exists()

    saved_data = pd.read_csv(output_path)

    assert len(saved_data) == 3


def test_save_query_result_creates_folder(tmp_path: Path) -> None:
    """Check automatic output-folder creation."""

    output_folder = tmp_path / "new_folder"

    data = pd.DataFrame({"value": [10]})

    save_query_result(data, "result.csv", output_folder)

    assert output_folder.exists()


def test_get_total_records(test_table: str, populated_connection) -> None:
    """Check counting table records."""

    result = get_total_records(populated_connection, test_table)

    assert result.loc[0, "total_records"] == 5


def test_grouped_summary_sum(test_table: str, populated_connection) -> None:
    """Check grouped SUM calculation."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        top_n=10,
    )

    wheat_value = result.loc[result["item"] == "Wheat", "summary_value"].iloc[0]

    rice_value = result.loc[result["item"] == "Rice", "summary_value"].iloc[0]

    assert wheat_value == 90.0
    assert rice_value == 60.0


def test_grouped_summary_average(test_table: str, populated_connection) -> None:
    """Check grouped AVG calculation."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="AVG",
    )

    wheat_value = result.loc[result["item"] == "Wheat", "summary_value"].iloc[0]

    rice_value = result.loc[result["item"] == "Rice", "summary_value"].iloc[0]

    assert wheat_value == 30.0
    assert rice_value == 30.0


def test_grouped_summary_min(test_table: str, populated_connection) -> None:
    """Check grouped MIN calculation."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="MIN",
    )

    wheat_value = result.loc[result["item"] == "Wheat", "summary_value"].iloc[0]

    assert wheat_value == 10.0


def test_grouped_summary_max(test_table: str, populated_connection) -> None:
    """Check grouped MAX calculation."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="MAX",
    )

    wheat_value = result.loc[result["item"] == "Wheat", "summary_value"].iloc[0]

    assert wheat_value == 50.0


def test_grouped_summary_count(test_table: str, populated_connection) -> None:
    """Check grouped COUNT calculation."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="COUNT",
    )

    wheat_count = result.loc[result["item"] == "Wheat", "summary_value"].iloc[0]

    assert wheat_count == 3


def test_grouped_summary_invalid_aggregation(
    test_table: str, populated_connection
) -> None:
    """Check rejection of unsupported aggregation."""

    with pytest.raises(ValueError):
        get_grouped_summary(
            connection=populated_connection,
            table_name=test_table,
            group_column="item",
            value_column="production",
            aggregation="MEDIAN",
        )


def test_grouped_summary_lowercase_aggregation(
    test_table: str, populated_connection
) -> None:
    """Check lowercase aggregation names."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="sum",
    )

    assert not result.empty


def test_grouped_summary_top_n(test_table: str, populated_connection) -> None:
    """Check limiting grouped results."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        top_n=1,
    )

    assert len(result) == 1


def test_grouped_summary_descending(test_table: str, populated_connection) -> None:
    """Check descending result order."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        descending=True,
    )

    assert result.iloc[0]["summary_value"] >= result.iloc[-1]["summary_value"]


def test_grouped_summary_ascending(test_table: str, populated_connection) -> None:
    """Check ascending result order."""

    # The opposite sort direction is important when finding the lowest producing
    # crops.
    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        descending=False,
    )

    assert result.iloc[0]["summary_value"] <= result.iloc[-1]["summary_value"]


def test_yearly_summary(test_table: str, populated_connection) -> None:
    """Check yearly SUM calculation."""

    result = get_yearly_summary(
        connection=populated_connection,
        table_name=test_table,
        year_column="year",
        value_column="production",
        aggregation="SUM",
    )

    year_2020 = result.loc[result["year"] == 2020, "summary_value"].iloc[0]

    year_2021 = result.loc[result["year"] == 2021, "summary_value"].iloc[0]

    assert year_2020 == 30.0
    assert year_2021 == 120.0


def test_yearly_summary_average(test_table: str, populated_connection) -> None:
    """Check yearly AVG calculation."""

    result = get_yearly_summary(
        connection=populated_connection,
        table_name=test_table,
        year_column="year",
        value_column="production",
        aggregation="AVG",
    )

    year_2020 = result.loc[result["year"] == 2020, "summary_value"].iloc[0]

    assert year_2020 == 15.0


def test_yearly_summary_invalid_aggregation(
    test_table: str, populated_connection
) -> None:
    """Check invalid yearly aggregation."""

    with pytest.raises(ValueError):
        get_yearly_summary(
            connection=populated_connection,
            table_name=test_table,
            year_column="year",
            value_column="production",
            aggregation="MEDIAN",
        )


def test_rename_result_column() -> None:
    """Check renaming a dataframe column."""

    data = pd.DataFrame({"summary_value": [10, 20]})

    result = rename_result_column(data, "summary_value", "total_production")

    assert "total_production" in result.columns

    assert "summary_value" not in result.columns


def test_rename_does_not_change_original() -> None:
    """Check that the original dataframe stays unchanged."""

    # Renaming a result should not change the original DataFrame reused by the caller.
    original_data = pd.DataFrame({"summary_value": [10]})

    rename_result_column(original_data, "summary_value", "new_value")

    assert "summary_value" in original_data.columns


def test_run_and_save_query(
    test_table: str, populated_connection, tmp_path: Path
) -> None:
    """Check running and saving a SQL query."""

    result = run_and_save_query(
        connection=populated_connection,
        query=f"""
        SELECT *
        FROM {test_table};
        """,
        title="Test Query",
        file_name="query.csv",
        output_folder=tmp_path,
    )

    assert len(result) == 5
    assert (tmp_path / "query.csv").exists()


def test_process_query_result(tmp_path: Path) -> None:
    """Check displaying and saving query results."""

    data = pd.DataFrame({"value": [10, 20]})

    output_path = process_query_result(
        data=data, title="Test Result", file_name="result.csv", output_folder=tmp_path
    )

    assert output_path.exists()


# Simulate a missing analytical table and check the integration result.
def test_missing_table(test_table: str, test_connection) -> None:
    """Check querying a table that does not exist."""

    with pytest.raises(Error):
        get_total_records(test_connection, test_table + "_missing")


def test_missing_group_column(test_table: str, populated_connection) -> None:
    """Check a group column that does not exist."""

    with pytest.raises(Error):
        get_grouped_summary(
            connection=populated_connection,
            table_name=test_table,
            group_column="missing_column",
            value_column="production",
        )


def test_missing_value_column(test_table: str, populated_connection) -> None:
    """Check a value column that does not exist."""

    with pytest.raises(Error):
        get_grouped_summary(
            connection=populated_connection,
            table_name=test_table,
            group_column="item",
            value_column="missing_column",
        )


def test_top_n_one(test_table: str, populated_connection) -> None:
    """Check the smallest useful top_n value."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        top_n=1,
    )

    assert len(result) == 1


def test_large_top_n(test_table: str, populated_connection) -> None:
    """Check top_n larger than available groups."""

    result = get_grouped_summary(
        connection=populated_connection,
        table_name=test_table,
        group_column="item",
        value_column="production",
        top_n=1000,
    )

    assert len(result) == 2


def test_save_empty_query_result(tmp_path: Path) -> None:
    """Check saving an empty dataframe with columns."""

    empty_result = pd.DataFrame(
        {"item": pd.Series(dtype="object"), "production": pd.Series(dtype="float64")}
    )

    output_path = save_query_result(
        data=empty_result, file_name="empty.csv", output_folder=tmp_path
    )

    assert output_path.exists()

    loaded_result = pd.read_csv(output_path)

    assert loaded_result.empty

    assert list(loaded_result.columns) == ["item", "production"]


# Check the configured connection using the live test environment.
def test_create_database(mysql_connection) -> None:
    assert mysql_connection.is_connected()
    assert (
        run_query(mysql_connection, "SELECT DATABASE() AS db").iloc[0, 0]
        == "crop_production_db"
    )


# Verify that invalid crop records are rejected before database writes.
@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "missing_numeric",
        "all_missing",
        "missing_group",
        "numeric_text",
        "invalid_text",
        "duplicate",
        "infinite",
        "negative",
        "zero_area",
        "fractional_year",
        "ratio",
        "missing_column",
    ],
)
def test_invalid_dataset(sample_data, case) -> None:
    data = sample_data.copy()
    if case == "empty":
        data = data.iloc[:0]
    elif case == "missing_numeric":
        data.loc[0, "production"] = float("nan")
    elif case == "all_missing":
        data["production"] = float("nan")
    elif case == "missing_group":
        data.loc[0, "item"] = None
    elif case in {"numeric_text", "invalid_text"}:
        data["production"] = "20" if case == "numeric_text" else "invalid"
    elif case == "duplicate":
        data = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    elif case == "infinite":
        data.loc[0, "production"] = float("inf")
    elif case == "negative":
        data.loc[0, "production"] = -1.0
    elif case == "zero_area":
        data.loc[0, "area_harvested"] = 0.0
    elif case == "fractional_year":
        data["year"] = data["year"].astype(float)
        data.loc[0, "year"] = 2020.5
    elif case == "ratio":
        data.loc[0, "productivity_ratio"] = 99.0
    else:
        data = data.drop(columns="yield")
    with pytest.raises(ValueError):
        validate_dataset(data)


# Inspect the live test table's schema and keys.
def test_schema(populated_connection, test_table) -> None:
    result = run_query(populated_connection, f"SHOW COLUMNS FROM {test_table}")
    assert result["Type"].tolist() == [
        "varchar(255)",
        "varchar(255)",
        "int",
        "double",
        "double",
        "double",
        "double",
    ]
    create_indexes(populated_connection, test_table)


# Check that non-ASCII crop or area labels survive a database round trip.
def test_unicode(populated_connection, test_table, sample_data) -> None:
    data = sample_data.iloc[[0]].copy()
    data.loc[:, "area"] = "Türkiye"
    save_dataset(data, populated_connection, test_table, if_exists="append")
    result = run_query(
        populated_connection,
        f"SELECT area FROM {test_table} WHERE area = %s",
        ("Türkiye",),
    )
    assert result["area"].tolist() == ["Türkiye"]


# Make sure a failed database write rolls back rather than leaving partial changes.
def test_rollback(populated_connection, test_table, sample_data) -> None:
    # The first row in the batch is new; the duplicate must cause the entire failed
    # batch to roll back.
    new_row = sample_data.iloc[[1]].copy()
    new_row.loc[:, "area"] = "Rollback region"
    batch = pd.concat([new_row, sample_data.iloc[[0]]], ignore_index=True)
    with pytest.raises(IntegrityError) as error:
        save_dataset(batch, populated_connection, test_table, if_exists="append")
    assert error.value.errno == 1062
    assert get_total_records(populated_connection, test_table).iloc[0, 0] == 5
    assert run_query(
        populated_connection,
        f"SELECT area FROM {test_table} WHERE area = %s",
        ("Rollback region",),
    ).empty


# Verify that unsafe SQL identifiers are rejected.
@pytest.mark.parametrize("name", ["bad name", "a;b", "a`b", "", "1table"])
def test_invalid_identifier(name: str) -> None:
    with pytest.raises(ValueError):
        quote_identifier(name)


# Check weighted yield against a calculation based on total production and area.
def test_weighted_yield(populated_connection, test_table) -> None:
    result = get_weighted_yield(populated_connection, test_table, "item")
    assert result["calculated_yield_kg_ha"].tolist() == [1000.0, 1000.0]


# Check the growth result against the sample's known endpoint or annual values.
def test_growth(populated_connection, test_table) -> None:
    result = get_percentage_growth(populated_connection, test_table, "item")
    assert dict(zip(result["item"], result["growth_pct"])) == {
        "Rice": 100.0,
        "Wheat": 700.0,
    }


# Verify the SQL yield discrepancy results against the sample data.
def test_discrepancies(populated_connection, test_table) -> None:
    # The deliberately inconsistent sample lets the query's discrepancy flags be
    # checked.
    assert len(get_yield_discrepancies(populated_connection, test_table)) == 5


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    """Run all SQL unit and edge-case tests."""
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))


if __name__ == "__main__":
    main()
