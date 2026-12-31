"""
sql_operations.py

Create the MySQL database,
run SQL queries and save results.
"""

from database_config import DB_NAME, get_connection
from mysql.connector.abstracts import MySQLConnectionAbstract
from pathlib import Path
from typing import Literal

import pandas as pd
import numpy as np
import re

# Get the main project folder.
BASE_DIR = Path(__file__).resolve().parent.parent


# Keep important file paths in one place.
INPUT_FILE = BASE_DIR / "outputs" / "analytical_crop_data.csv"
OUTPUT_FOLDER = BASE_DIR / "outputs"
TABLE_NAME = "crop_production"


# Read the CSV records before importing them into the database.
def load_dataset(file_path: Path) -> pd.DataFrame:
    """Read a CSV dataset."""

    # Load the CSV file.
    data = pd.read_csv(file_path)

    return data


# Get the configured MySQL connection for the database operations.
def create_database() -> MySQLConnectionAbstract:
    return get_connection()


# Validate records and handle the requested write mode before storing them in MySQL.
def save_dataset(
    data: pd.DataFrame,
    connection: MySQLConnectionAbstract,
    table_name: str,
    if_exists: Literal["fail", "replace", "append", "delete_rows"] = "replace",
    keep_index: bool = False,
) -> None:
    # Validate the DataFrame before issuing any table writes. The area/crop/year key
    # keeps observations unique.
    validate_dataset(data)
    if keep_index:
        raise ValueError("The crop schema does not store dataframe indexes.")
    if if_exists not in {"fail", "replace", "append", "delete_rows"}:
        raise ValueError("Unsupported write mode.")
    table = quote_identifier(table_name)
    cursor = connection.cursor()
    try:
        cursor.execute(
            f"""CREATE TABLE {'IF NOT EXISTS' if if_exists != 'fail' else ''} {table} (
            area VARCHAR(255) NOT NULL,
            item VARCHAR(255) NOT NULL,
            `year` INT NOT NULL,
            area_harvested DOUBLE NOT NULL,
            `yield` DOUBLE NOT NULL,
            production DOUBLE NOT NULL,
            productivity_ratio DOUBLE NOT NULL,
            PRIMARY KEY (area, item, `year`),
            INDEX crop_item_idx (item),
            INDEX crop_year_idx (`year`)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin"""
        )
        if if_exists in {"replace", "delete_rows"}:
            cursor.execute(f"DELETE FROM {table}")
        columns = ", ".join(quote_identifier(c) for c in COLUMNS)
        query = f"INSERT INTO {table} ({columns}) VALUES (%s,%s,%s,%s,%s,%s,%s)"
        rows = [
            (str(a), str(i), int(y), float(h), float(v), float(p), float(r))
            for a, i, y, h, v, p, r in data[COLUMNS].itertuples(index=False, name=None)
        ]
        for start in range(0, len(rows), 1000):
            cursor.executemany(query, rows[start : start + 1000])
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()


# Execute a parameterized query and convert the returned records to a DataFrame.
def run_query(
    connection: MySQLConnectionAbstract, query: str, parameters=None
) -> pd.DataFrame:
    cursor = connection.cursor()
    try:
        cursor.execute(query, parameters)
        rows = cursor.fetchall()
        description = cursor.description
        if description is None:
            return pd.DataFrame()

        columns = [column[0] for column in description]
        records = [
            (
                tuple(row[column] for column in columns)
                if isinstance(row, dict)
                else tuple(row)
            )
            for row in rows
        ]
        return pd.DataFrame.from_records(records, columns=columns, coerce_float=True)
    finally:
        cursor.close()


# Export the SQL result to its own CSV file.
def save_query_result(data: pd.DataFrame, file_name: str, output_folder: Path) -> Path:
    """Save a query result as a CSV file."""

    # Create the output folder if needed.
    output_folder.mkdir(parents=True, exist_ok=True)

    # Create the complete output path.
    output_path = output_folder / file_name

    # Save the query result.
    data.to_csv(output_path, index=False)

    return output_path


# Add a readable title before printing query results.
def print_title(title: str) -> None:
    """Print a simple section heading."""

    # Print the title and underline.
    print("\n" + title)

    print("-" * len(title))


# Print the query output with its section title.
def show_query_result(title: str, data: pd.DataFrame) -> None:
    """Display a SQL query result."""

    # Print the result heading.
    print_title(title)

    # Print the result table.
    print(data)


# Execute the query, display its result and save the result table.
def run_and_save_query(
    connection: MySQLConnectionAbstract,
    query: str,
    title: str,
    file_name: str,
    output_folder: Path,
    parameters=None,
) -> pd.DataFrame:
    """Run, display, and save a SQL query."""

    # Run the SQL query.
    result_data = run_query(connection, query, parameters)

    # Display the query result.
    show_query_result(title, result_data)

    # Save the result as a CSV file.
    save_query_result(result_data, file_name, output_folder)

    return result_data


# Count the rows in the chosen MySQL table.
def get_total_records(
    connection: MySQLConnectionAbstract, table_name: str
) -> pd.DataFrame:
    """Count the total records in a table."""

    # Create a query to count table records.
    query = f"""
    SELECT
        COUNT(*) AS total_records
    FROM {quote_identifier(table_name)};
    """

    # Run the query.
    result_data = run_query(connection, query)

    return result_data


# Build a grouped SQL query using a supported aggregate function.
def get_grouped_summary(
    connection: MySQLConnectionAbstract,
    table_name: str,
    group_column: str,
    value_column: str,
    aggregation: str = "SUM",
    top_n: int = 10,
    descending: bool = True,
) -> pd.DataFrame:
    """Calculate grouped totals or averages."""

    # Keep supported SQL aggregation methods.
    allowed_aggregations = {"SUM", "AVG", "MIN", "MAX", "COUNT"}

    # Convert aggregation name to uppercase.
    aggregation = aggregation.upper()

    # Stop if an unsupported aggregation is used.
    if aggregation not in allowed_aggregations:
        raise ValueError(f"Unsupported aggregation: {aggregation}")

    # Choose the sorting direction.
    sort_order = "DESC" if descending else "ASC"

    # Create a reusable grouped SQL query.
    query = f"""
    SELECT
        {quote_identifier(group_column)},
        {aggregation}({quote_identifier(value_column)}) AS summary_value
    FROM {quote_identifier(table_name)}
    GROUP BY {quote_identifier(group_column)}
    ORDER BY summary_value {sort_order}, {quote_identifier(group_column)} ASC
    LIMIT {int(top_n)};
    """

    # Run the grouped query.
    result_data = run_query(connection, query)

    return result_data


# Use SQL to summarize the chosen measure separately for each year.
def get_yearly_summary(
    connection: MySQLConnectionAbstract,
    table_name: str,
    year_column: str,
    value_column: str,
    aggregation: str = "SUM",
) -> pd.DataFrame:
    """Calculate a summary value for each year."""

    # Keep supported SQL aggregation methods.
    allowed_aggregations = {"SUM", "AVG", "MIN", "MAX", "COUNT"}

    # Convert aggregation name to uppercase.
    aggregation = aggregation.upper()

    # Stop if the aggregation is not supported.
    if aggregation not in allowed_aggregations:
        raise ValueError(f"Unsupported aggregation: {aggregation}")

    # Create a reusable yearly query.
    query = f"""
    SELECT
        {quote_identifier(year_column)},
        {aggregation}({quote_identifier(value_column)}) AS summary_value
    FROM {quote_identifier(table_name)}
    GROUP BY {quote_identifier(year_column)}
    ORDER BY {quote_identifier(year_column)};
    """

    # Run the yearly query.
    result_data = run_query(connection, query)

    return result_data


# Rename the result column on a copy of the table.
def rename_result_column(
    data: pd.DataFrame, old_column: str, new_column: str
) -> pd.DataFrame:
    """Rename a result column."""

    # Copy the dataframe before changing it.
    renamed_data = data.copy()

    # Rename the selected column.
    renamed_data = renamed_data.rename(columns={old_column: new_column})

    return renamed_data


# Display an already calculated query result and write it to CSV.
def process_query_result(
    data: pd.DataFrame, title: str, file_name: str, output_folder: Path
) -> Path:
    """Display and save a query result."""

    # Display the result.
    show_query_result(title, data)

    # Save the result.
    output_path = save_query_result(data, file_name, output_folder)

    return output_path


# Run the standard crop production queries and save their outputs.
def run_sql_analysis(
    connection: MySQLConnectionAbstract,
    table_name: str,
    output_folder: Path,
    top_n: int = 10,
) -> None:
    """Run the SQL analysis for the crop project."""

    # Find the total number of records.
    record_result = get_total_records(connection, table_name)

    process_query_result(
        record_result, "Total Records", "sql_total_records.csv", output_folder
    )

    # Find crops with the highest production.
    crop_result = get_grouped_summary(
        connection=connection,
        table_name=table_name,
        group_column="item",
        value_column="production",
        aggregation="SUM",
        top_n=top_n,
        descending=True,
    )

    crop_result = rename_result_column(crop_result, "summary_value", "total_production")

    process_query_result(crop_result, "Top Crops", "sql_top_crops.csv", output_folder)

    # Find regions with the highest production.
    region_result = get_grouped_summary(
        connection=connection,
        table_name=table_name,
        group_column="area",
        value_column="production",
        aggregation="SUM",
        top_n=top_n,
        descending=True,
    )

    region_result = rename_result_column(
        region_result, "summary_value", "total_production"
    )

    process_query_result(
        region_result, "Top Regions", "sql_top_regions.csv", output_folder
    )

    # Find total production for each year.
    yearly_result = get_yearly_summary(
        connection=connection,
        table_name=table_name,
        year_column="year",
        value_column="production",
        aggregation="SUM",
    )

    yearly_result = rename_result_column(
        yearly_result, "summary_value", "total_production"
    )

    process_query_result(
        yearly_result, "Yearly Production", "sql_yearly_production.csv", output_folder
    )

    # Find crops with the highest productivity.
    productive_crop_result = get_grouped_summary(
        connection=connection,
        table_name=table_name,
        group_column="item",
        value_column="productivity_ratio",
        aggregation="AVG",
        top_n=top_n,
        descending=True,
    )

    productive_crop_result = rename_result_column(
        productive_crop_result, "summary_value", "average_productivity"
    )

    process_query_result(
        productive_crop_result,
        "Top Productive Crops",
        "sql_productive_crops.csv",
        output_folder,
    )

    # Find regions with the highest productivity.
    productive_region_result = get_grouped_summary(
        connection=connection,
        table_name=table_name,
        group_column="area",
        value_column="productivity_ratio",
        aggregation="AVG",
        top_n=top_n,
        descending=True,
    )

    productive_region_result = rename_result_column(
        productive_region_result, "summary_value", "average_productivity"
    )

    process_query_result(
        productive_region_result,
        "Top Productive Regions",
        "sql_productive_regions.csv",
        output_folder,
    )

    # Find crops with the highest average yield.
    yield_result = get_grouped_summary(
        connection=connection,
        table_name=table_name,
        group_column="item",
        value_column="yield",
        aggregation="AVG",
        top_n=top_n,
        descending=True,
    )

    yield_result = rename_result_column(yield_result, "summary_value", "average_yield")

    process_query_result(
        yield_result, "Average Yield", "sql_average_yield.csv", output_folder
    )


# Reject unsafe table or column names before including them in SQL.
def quote_identifier(name: str) -> str:
    # SQL identifiers cannot be bound as ordinary query values, so restrict the
    # allowed table and column names.
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid SQL identifier: {name}")
    return "`" + name + "`"


COLUMNS = [
    "area",
    "item",
    "year",
    "area_harvested",
    "yield",
    "production",
    "productivity_ratio",
]
KEYS = ["area", "item", "year"]
ORIGINAL_REPORTS = [
    "sql_total_records.csv",
    "sql_top_crops.csv",
    "sql_top_regions.csv",
    "sql_yearly_production.csv",
    "sql_productive_crops.csv",
    "sql_productive_regions.csv",
    "sql_average_yield.csv",
]


# Check the table schema, unique crop keys and numeric fields before writing.
def validate_dataset(data: pd.DataFrame) -> None:
    if data.empty or set(data.columns) != set(COLUMNS):
        raise ValueError("Empty dataset or unexpected columns.")
    if data.isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError("Missing values or duplicate crop records.")
    numeric = data[COLUMNS[2:]]
    if not all(pd.api.types.is_numeric_dtype(numeric[c]) for c in numeric):
        raise ValueError("Non-numeric measurements.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite measurements.")
    if (numeric < 0).any().any() or (data.area_harvested <= 0).any():
        raise ValueError("Invalid measurements.")
    if not (data.year.mod(1).eq(0) & data.year.between(1, 9999)).all():
        raise ValueError("Invalid years.")
    if not np.allclose(data.productivity_ratio, data.production / data.area_harvested):
        raise ValueError("Invalid productivity ratios.")


# Check the existing indexes and create the required ones where needed.
def create_indexes(connection: MySQLConnectionAbstract, table_name: str) -> None:
    indexes = run_query(connection, f"SHOW INDEX FROM {quote_identifier(table_name)}")
    for name, columns in {
        "PRIMARY": ["area", "item", "year"],
        "crop_item_idx": ["item"],
        "crop_year_idx": ["year"],
    }.items():
        found = indexes[indexes["Key_name"] == name].sort_values("Seq_in_index")
        if found["Column_name"].tolist() != columns:
            raise RuntimeError(f"Missing or incorrect index: {name}")
        if name == "PRIMARY" and not found["Non_unique"].eq(0).all():
            raise RuntimeError("Primary key is not unique.")


# Use SQL totals to calculate area-weighted yield in kg per hectare.
def get_weighted_yield(
    connection: MySQLConnectionAbstract, table_name: str, group: str
) -> pd.DataFrame:
    # Compute the weighted yield from SQL sums to match the analytical CSV
    # calculation.
    table, column = quote_identifier(table_name), quote_identifier(group)
    return run_query(
        connection,
        f"""SELECT {column}, SUM(production) AS production,
        SUM(area_harvested) AS area_harvested,
        1.0 * SUM(production) / SUM(area_harvested) AS weighted_productivity_t_ha,
        1000.0 * SUM(production) / SUM(area_harvested) AS calculated_yield_kg_ha
        FROM {table} GROUP BY {column} ORDER BY {column}""",
    )


# Use SQL endpoint summaries to calculate comparable production and yield changes.
def get_percentage_growth(
    connection: MySQLConnectionAbstract, table_name: str, group: str
) -> pd.DataFrame:
    table, column = quote_identifier(table_name), quote_identifier(group)
    return run_query(
        connection,
        f"""WITH bounds AS (SELECT MIN(`year`) AS first_year, MAX(`year`) AS last_year
            FROM {table}),
        a AS (SELECT {column}, SUM(production) AS first_year_value
            FROM {table}, bounds WHERE `year` = first_year GROUP BY {column}),
        b AS (SELECT {column}, SUM(production) AS last_year_value
            FROM {table}, bounds WHERE `year` = last_year GROUP BY {column})
        SELECT a.{column}, first_year_value, last_year_value,
        last_year_value-first_year_value AS growth_value, first_year, last_year,
        100.0*(last_year_value-first_year_value)/NULLIF(first_year_value,0)
            AS growth_pct
        FROM a JOIN b ON a.{column}=b.{column} CROSS JOIN bounds ORDER BY a.{column}""",
    )


# Compare reported yield with production divided by area and flag inconsistent rows.
def get_yield_discrepancies(
    connection: MySQLConnectionAbstract, table_name: str
) -> pd.DataFrame:
    table = quote_identifier(table_name)
    return run_query(
        connection,
        f"""WITH review AS (SELECT *, productivity_ratio*1000 AS calculated_yield,
        100.0*ABS(productivity_ratio*1000-`yield`)/NULLIF(ABS(`yield`),0)
            AS relative_difference_pct FROM {table})
        SELECT * FROM review WHERE relative_difference_pct > 5
            OR (`yield`=0 AND calculated_yield<>0)
        ORDER BY area,item,`year`""",
    )


# Export weighted yield, growth and discrepancy reports using MySQL queries.
def run_additional_sql(
    connection: MySQLConnectionAbstract, table_name: str, folder: Path
) -> None:
    for group in ["year", "item", "area"]:
        save_query_result(
            get_weighted_yield(connection, table_name, group),
            f"sql_weighted_yield_by_{group}.csv",
            folder,
        )
    for group in ["item", "area"]:
        save_query_result(
            get_percentage_growth(connection, table_name, group),
            f"sql_percentage_growth_by_{group}.csv",
            folder,
        )
    save_query_result(
        get_yield_discrepancies(connection, table_name),
        "sql_yield_discrepancies.csv",
        folder,
    )
    save_query_result(
        run_query(
            connection,
            f"SELECT * FROM {quote_identifier(table_name)} "
            "WHERE production=0 ORDER BY area,item,`year`",
        ),
        "sql_zero_production.csv",
        folder,
    )


# Compare sorted report rows and allow for small floating-point differences.
def reports_match(
    actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str]
) -> bool:
    try:
        pd.testing.assert_frame_equal(
            actual.sort_values(keys).reset_index(drop=True),
            expected.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-8,
        )
    except (AssertionError, KeyError):
        return False
    return True


# Compare database records and calculated SQL reports with expected results.
def verify_sql_outputs(
    data: pd.DataFrame,
    connection: MySQLConnectionAbstract,
    table_name: str,
    folder: Path,
    top_n: int = 10,
) -> None:
    # Read the database and compare the exported summaries with the independently
    # calculated analytical results.
    checks: dict[str, bool] = {}
    table = quote_identifier(table_name)
    stored = run_query(connection, f"SELECT * FROM {table}")
    data = data[COLUMNS]
    integrity = run_query(connection, f"CHECK TABLE {table}")
    checks["Database integrity"] = bool(
        (integrity["Msg_type"].eq("status") & integrity["Msg_text"].eq("OK")).any()
        and not integrity["Msg_type"].eq("error").any()
    )
    checks["Database rows and columns"] = stored.shape == data.shape
    checks["Database missing values"] = not bool(stored.isna().any().any())
    checks["Database duplicate keys"] = not bool(stored.duplicated(KEYS).any())
    checks["Database matches analytical CSV"] = reports_match(stored, data, KEYS)
    expected: dict[str, tuple[pd.DataFrame, list[str]]] = {}
    expected["sql_total_records.csv"] = (
        pd.DataFrame({"total_records": [len(data)]}),
        ["total_records"],
    )
    for name, group, value, method, label in [
        ("top_crops", "item", "production", "sum", "total_production"),
        ("top_regions", "area", "production", "sum", "total_production"),
        (
            "productive_crops",
            "item",
            "productivity_ratio",
            "mean",
            "average_productivity",
        ),
        (
            "productive_regions",
            "area",
            "productivity_ratio",
            "mean",
            "average_productivity",
        ),
        ("average_yield", "item", "yield", "mean", "average_yield"),
    ]:
        result = data.groupby(group)[value].agg(method).rename(label).reset_index()
        result = result.sort_values([label, group], ascending=[False, True]).head(top_n)
        expected[f"sql_{name}.csv"] = (result, [group])
    expected["sql_yearly_production.csv"] = (
        data.groupby("year").production.sum().rename("total_production").reset_index(),
        ["year"],
    )
    for group in ["year", "item", "area"]:
        result = (
            data.groupby(group)[["production", "area_harvested"]].sum().reset_index()
        )
        result["weighted_productivity_t_ha"] = result.production / result.area_harvested
        result["calculated_yield_kg_ha"] = result.weighted_productivity_t_ha * 1000
        expected[f"sql_weighted_yield_by_{group}.csv"] = (result, [group])
    first, last = data.year.min(), data.year.max()
    for group in ["item", "area"]:
        a = (
            data[data.year == first]
            .groupby(group)
            .production.sum()
            .rename("first_year_value")
        )
        b = (
            data[data.year == last]
            .groupby(group)
            .production.sum()
            .rename("last_year_value")
        )
        result = pd.concat([a, b], axis=1, join="inner").reset_index()
        result["growth_value"] = result.last_year_value - result.first_year_value
        result["first_year"], result["last_year"] = first, last
        result["growth_pct"] = (
            100 * result.growth_value / result.first_year_value.replace(0, np.nan)
        )
        expected[f"sql_percentage_growth_by_{group}.csv"] = (result, [group])
    calculated = data.productivity_ratio * 1000
    difference = (calculated - data["yield"]).abs()
    percentage = 100 * difference / data["yield"].replace(0, np.nan)
    flagged = data.assign(
        calculated_yield=calculated, relative_difference_pct=percentage
    )
    flagged = flagged[(percentage > 5) | ((data["yield"] == 0) & (difference > 0))]
    zero = data[data.production == 0]
    expected["sql_yield_discrepancies.csv"] = (flagged, KEYS)
    expected["sql_zero_production.csv"] = (zero, KEYS)
    for name, (result, keys) in expected.items():
        path = folder / name
        try:
            actual = load_dataset(path)
            checks[name] = reports_match(actual, result, keys)
            print(f"{name}: {path.stat().st_size} bytes")
            if name not in ORIGINAL_REPORTS:
                eda = folder / name.replace("sql_", "eda_", 1)
                checks[f"EDA consistency: {name}"] = reports_match(
                    actual, load_dataset(eda), keys
                )
        except (OSError, ValueError, pd.errors.ParserError):
            checks[f"Readable SQL/EDA report: {name}"] = False
    checks["Analytical record count"] = len(stored) == 44242
    checks["Geographical area count"] = stored["area"].nunique() == 199
    checks["China aggregate exclusion"] = not bool(stored["area"].eq("China").any())
    checks["Analytical zero production count"] = len(zero) == 16
    try:
        cleaned = load_dataset(folder / "cleaned_crop_data.csv")
        validate_dataset(cleaned)
        checks["Analytical source consistency"] = reports_match(
            data, prepare_analytical_source(cleaned), KEYS
        )
        audit_path = folder / "cleaning_audit" / "cleaning_audit.csv"
        audit = load_dataset(audit_path).set_index("check")["count"]
        calculated_cleaned = cleaned.productivity_ratio * 1000
        difference_cleaned = (calculated_cleaned - cleaned["yield"]).abs()
        percentage_cleaned = (
            100 * difference_cleaned / cleaned["yield"].replace(0, np.nan)
        )
        flagged_cleaned = (percentage_cleaned > 5) | (
            (cleaned["yield"] == 0) & (difference_cleaned > 0)
        )
        for key, count in {
            "final_rows": len(cleaned),
            "zero_production_records_retained": int(cleaned.production.eq(0).sum()),
            "yield_discrepancies_flagged": int(flagged_cleaned.sum()),
        }.items():
            checks[f"Cleaning audit: {key}"] = bool(audit.get(key) == count)
    except (OSError, ValueError, KeyError):
        checks["Cleaning audit and analytical source readable"] = False
    print(f"Database records: {len(stored)}; columns: {len(stored.columns)}")
    print(f"Zero-production records: {len(zero)}; yield discrepancies: {len(flagged)}")
    audit_name = "sql_database_audit.csv"
    checks["Expected analytical report files"] = set(expected).issubset(
        {p.name for p in folder.glob("sql_*.csv")}
    )
    save_query_result(
        pd.DataFrame(
            {
                "check": list(checks),
                "status": ["PASS" if v else "FAIL" for v in checks.values()],
            }
        ),
        audit_name,
        folder,
    )
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print(f"{sum(checks.values())}/{len(checks)} checks passed")
    if not all(checks.values()):
        raise RuntimeError("SQL verification failed. Review sql_database_audit.csv.")
    print("ALL SQL VERIFICATION CHECKS PASSED")


# Remove the overlapping China total and normalize the known geographical spelling.
def prepare_analytical_source(cleaned: pd.DataFrame) -> pd.DataFrame:
    data = cleaned.loc[cleaned["area"].ne("China")].copy()
    data["area"] = data["area"].replace({"C\ufffdte d'Ivoire": "Côte d'Ivoire"})
    return data


# Load the prepared data, run the SQL analysis and check the resulting reports.
def main() -> None:
    """Start the crop SQL operations program."""

    # Load and validate the analytical crop dataset.
    crop_data = load_dataset(INPUT_FILE)
    validate_dataset(crop_data)
    cleaned = load_dataset(OUTPUT_FOLDER / "cleaned_crop_data.csv")
    validate_dataset(cleaned)
    if not reports_match(crop_data, prepare_analytical_source(cleaned), KEYS):
        raise ValueError("Analytical CSV does not match the cleaned source.")
    if len(crop_data) != 44242 or crop_data["area"].nunique() != 199:
        raise ValueError("Unexpected analytical dataset size for this project.")

    # Create the MySQL database connection.
    database_connection = create_database()

    try:
        # Save the crop dataset in MySQL.
        save_dataset(
            data=crop_data,
            connection=database_connection,
            table_name=TABLE_NAME,
            if_exists="replace",
            keep_index=False,
        )

        # Run the crop SQL analysis.
        run_sql_analysis(
            connection=database_connection,
            table_name=TABLE_NAME,
            output_folder=OUTPUT_FOLDER,
            top_n=10,
        )

        create_indexes(database_connection, TABLE_NAME)
        run_additional_sql(database_connection, TABLE_NAME, OUTPUT_FOLDER)
        verify_sql_outputs(crop_data, database_connection, TABLE_NAME, OUTPUT_FOLDER)

    finally:
        # Always close the database connection.
        database_connection.close()

    # Display the final message.
    print_title("SQL Completed")

    print("Database saved successfully.")

    print(f"MySQL database: {DB_NAME}")


# Start the program only when this file is run directly.
if __name__ == "__main__":
    main()
