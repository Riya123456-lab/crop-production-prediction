"""
data_cleaning_processing.py

Clean and prepare the crop production dataset.
"""

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

# Get the main project folder.
BASE_DIR = Path(__file__).resolve().parent.parent

# Keep important folder paths in one place.
DATA_FOLDER = BASE_DIR / "Data Set"
OUTPUT_FOLDER = BASE_DIR / "outputs"


# Find the source workbook without hard-coding its filename.
def get_excel_file(folder_path: Path) -> Path:
    """Find the first Excel file inside a folder."""

    # Find Excel files and sort them by name.
    excel_file_list = sorted(folder_path.glob("*.xlsx"))

    # Stop if no Excel file is available.
    if not excel_file_list:
        raise FileNotFoundError(f"No Excel file found in: {folder_path}")

    return excel_file_list[0]


# Read the source Excel workbook into a DataFrame.
def load_dataset(file_path: Path) -> pd.DataFrame:
    """Load an Excel dataset."""

    data = pd.read_excel(file_path)

    return data


# Standardize headers before using them in the cleaning steps.
def clean_column_names(data: pd.DataFrame) -> pd.DataFrame:
    """Make column names simple and consistent."""

    # Make a copy so the original dataframe is not changed.
    cleaned_data = data.copy()

    # Convert column names into simple snake_case names.
    cleaned_data.columns = (
        cleaned_data.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )

    return cleaned_data


# Keep the columns needed for the analysis and discard the others.
def keep_selected_columns(
    data: pd.DataFrame, columns_to_keep: list[str]
) -> pd.DataFrame:
    """Keep selected columns from a dataframe."""

    # Find requested columns that are missing.
    missing_columns = [
        column for column in columns_to_keep if column not in data.columns
    ]

    # Stop if required columns are missing.
    if missing_columns:
        raise ValueError("Missing columns: " + ", ".join(missing_columns))

    selected_data = data[columns_to_keep].copy()

    return selected_data


# Drop incomplete rows only where the specified fields are required.
def remove_missing_rows(
    data: pd.DataFrame, required_columns: list[str]
) -> pd.DataFrame:
    """Remove rows with missing values in selected columns."""

    # Find required columns that are missing.
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    # Stop if required columns are missing.
    if missing_columns:
        raise ValueError("Columns not found: " + ", ".join(missing_columns))

    # Remove rows containing missing required values.
    cleaned_data = data.dropna(subset=required_columns).copy()

    return cleaned_data


# Turn numeric-looking text into numbers before doing calculations.
def convert_to_numeric(data: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Convert selected columns into numeric values."""

    # Make a copy before changing values.
    cleaned_data = data.copy()

    # Find requested columns that are missing.
    missing_columns = [
        column for column in numeric_columns if column not in cleaned_data.columns
    ]

    # Stop if requested columns are missing.
    if missing_columns:
        raise ValueError("Columns not found: " + ", ".join(missing_columns))

    # Convert each selected column into numeric values.
    for column in numeric_columns:
        cleaned_data[column] = pd.to_numeric(cleaned_data[column], errors="coerce")

    # Remove rows where numeric conversion failed.
    cleaned_data = cleaned_data.dropna(subset=numeric_columns).copy()

    return cleaned_data


# Match the requested labels without being sensitive to letter case.
def find_required_values(
    data: pd.DataFrame, column_name: str, required_values: list[str]
) -> list:
    """Find required values from a selected column."""

    # Match normalized labels, but return the original spelling so isin() works on the
    # source values.
    # Check that the selected column exists.
    if column_name not in data.columns:
        raise ValueError(f"Column not found: {column_name}")

    # Create a lowercase lookup of available values.
    value_lookup = {
        str(value).strip().lower(): value
        for value in data[column_name].dropna().unique()
    }

    # Find requested values available in the column.
    found_values = [
        value_lookup[str(value).strip().lower()]
        for value in required_values
        if str(value).strip().lower() in value_lookup
    ]

    return found_values


# Keep matching measurements using the labels found in the source.
def filter_column_values(
    data: pd.DataFrame, column_name: str, required_values: list[str]
) -> pd.DataFrame:
    """Keep rows containing selected column values."""

    # Find the requested values in the dataset.
    found_values = find_required_values(
        data=data, column_name=column_name, required_values=required_values
    )

    # Create lowercase versions of found values.
    found_lowercase = {str(value).strip().lower() for value in found_values}

    # Find requested values that were not found.
    missing_values = [
        value
        for value in required_values
        if str(value).strip().lower() not in found_lowercase
    ]

    # Stop if a required value is missing.
    if missing_values:
        raise ValueError(
            "Required values not found: "
            + ", ".join(str(value) for value in missing_values)
        )

    # Keep rows containing the required values.
    filtered_data = data[data[column_name].isin(found_values)].copy()

    return filtered_data


# Reshape measurement rows so each crop, area and year has its own fields.
def pivot_table_data(
    data: pd.DataFrame,
    index_columns: list[str],
    column_name: str,
    value_column: str,
    aggregation: Literal["sum", "mean", "min", "max", "median", "count"] = "sum",
) -> pd.DataFrame:
    """Turn row values into separate columns."""

    # This helper supports aggregate pivots; the main cleaning pipeline checks for
    # conflicting measurements before reshaping.
    # Keep supported aggregation methods.
    allowed_aggregations = {"sum", "mean", "min", "max", "median", "count"}

    # Stop if the aggregation method is unsupported.
    if aggregation not in allowed_aggregations:
        raise ValueError(f"Unsupported aggregation: {aggregation}")

    # Store all columns needed for the pivot.
    required_columns = index_columns + [column_name, value_column]

    # Find required columns that are missing.
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    # Stop if required columns are missing.
    if missing_columns:
        raise ValueError("Columns not found: " + ", ".join(missing_columns))

    # Convert selected row values into columns.
    pivoted_data = data.pivot_table(
        index=index_columns,
        columns=column_name,
        values=value_column,
        aggfunc=aggregation,
    ).reset_index()

    # Remove the extra column heading created by pivoting.
    pivoted_data.columns.name = None

    return pivoted_data


# Remove repeated rows to avoid counting the same observations twice.
def remove_duplicate_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows from a dataframe."""

    cleaned_data = data.drop_duplicates().copy()

    return cleaned_data


def keep_positive_rows(data: pd.DataFrame, columns_to_check: list[str]) -> pd.DataFrame:
    """Keep rows with positive values in selected columns."""

    # Make a copy before filtering.
    cleaned_data = data.copy()

    # Find selected columns that are missing.
    missing_columns = [
        column for column in columns_to_check if column not in cleaned_data.columns
    ]

    # Stop if selected columns are missing.
    if missing_columns:
        raise ValueError("Columns not found: " + ", ".join(missing_columns))

    # Keep rows where every selected value is positive.
    for column in columns_to_check:
        cleaned_data = cleaned_data[cleaned_data[column] > 0]

    return cleaned_data.copy()


# Calculate the ratio only when the denominator is valid.
def create_ratio_column(
    data: pd.DataFrame, numerator: str, denominator: str, new_column: str
) -> pd.DataFrame:
    """Create a ratio from two numeric columns."""

    # Production is in tonnes and harvested area is in hectares, so the ratio used by
    # the project is tonnes per hectare.
    # Store the columns needed for the calculation.
    required_columns = [numerator, denominator]

    # Find required columns that are missing.
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    # Stop if required columns are missing.
    if missing_columns:
        raise ValueError("Columns not found: " + ", ".join(missing_columns))

    # Make a copy before adding the new column.
    result_data = data.copy()

    # Stop if the denominator contains zero.
    if (result_data[denominator] == 0).any():
        raise ValueError(f"{denominator} contains zero values.")

    # Calculate the requested ratio.
    result_data[new_column] = result_data[numerator] / result_data[denominator]

    return result_data


# Convert a column to the type expected by later processing steps.
def change_column_type(
    data: pd.DataFrame, column_name: str, data_type: type
) -> pd.DataFrame:
    """Change the data type of a selected column."""

    # Check that the selected column exists.
    if column_name not in data.columns:
        raise ValueError(f"Column not found: {column_name}")

    # Make a copy before changing the column.
    updated_data = data.copy()

    # Change the selected column datatype.
    updated_data[column_name] = updated_data[column_name].astype(data_type)

    return updated_data


# Create the output directory if needed and write the CSV.
def save_dataframe(
    data: pd.DataFrame, output_folder: Path, file_name: str, keep_index: bool = False
) -> Path:
    """Save a dataframe as a CSV file."""

    # Create the output folder if needed.
    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / file_name

    data.to_csv(output_path, index=keep_index)

    return output_path


# Print and save a summary of the cleaned dataset for inspection.
def show_summary(data: pd.DataFrame, output_path: Path) -> None:
    """Display a simple dataframe summary."""

    # Display basic dataset information.
    print("\nData cleaning completed")

    print("-" * 30)

    print("Rows:", data.shape[0])

    print("Columns:", data.shape[1])

    print("Saved file:", output_path)

    # Display the final column names.
    print("\nFinal columns:")

    print(list(data.columns))

    # Display remaining missing values.
    print("\nMissing values:")

    print(data.isnull().sum())


# Run the cleaning pipeline and keep a record of rejected measurements.
def clean_crop_dataset(
    data_folder: Path = DATA_FOLDER, audit_folder: Path | None = None
) -> pd.DataFrame:
    """Clean crop measurements and optionally save audit reports."""
    # Prefer the supplied FAOSTAT workbook. A fallback folder must be unambiguous.
    expected_file = data_folder / "FAOSTAT_data.xlsx"
    if expected_file.exists():
        excel_file = expected_file
    else:
        excel_file = get_excel_file(data_folder)
        excel_files = list(data_folder.glob("*.xlsx"))
        if len(excel_files) != 1:
            raise ValueError("Multiple Excel files found; use FAOSTAT_data.xlsx.")

    data = load_dataset(excel_file)
    data = clean_column_names(data)
    audit: dict[str, int] = {"original_rows": len(data)}
    columns = ["area", "item", "element", "year", "unit", "value"]
    data = keep_selected_columns(data, columns)

    # Treat blank text as missing and standardize measurement labels.
    for column in ["area", "item", "element", "unit"]:
        cleaned_text = data[column].astype("string").str.strip()
        data[column] = cleaned_text.mask(cleaned_text.eq(""))
    # The source contains a replacement character (U+FFFD) in this country name.
    data["area"] = data["area"].replace({"T\ufffdrkiye": "Türkiye"})
    data["element"] = data["element"].str.lower()
    data["unit"] = data["unit"].str.lower()

    before = len(data)
    data = remove_missing_rows(data, columns)
    audit["missing_rows_removed"] = before - len(data)

    # Keep the three FAOSTAT measurements only when their units match.
    units = {"area harvested": "ha", "yield": "kg/ha", "production": "t"}
    before = len(data)
    expected_units = data["element"].map(units)
    matching_units = expected_units.eq(data["unit"])
    data = data.loc[matching_units].copy()
    audit["unsupported_element_or_unit_rows"] = before - len(data)

    # Reject invalid numbers, but keep legitimate zero production or yield.
    before = len(data)
    for column in ["year", "value"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    valid = (
        np.isfinite(data["year"])
        & np.isfinite(data["value"])
        & data["year"].mod(1).eq(0)
        & data["year"].between(1, 9999)
        & data["value"].ge(0)
    )
    data = data.loc[valid].copy()
    audit["invalid_numeric_rows_removed"] = before - len(data)
    data["year"] = data["year"].astype(int)

    # Drop exact duplicates and reject conflicting values for the same measurement.
    before = len(data)
    data = remove_duplicate_rows(data)
    audit["duplicate_measurements_removed"] = before - len(data)
    keys = ["area", "item", "year", "element"]
    conflicts = data.loc[data.duplicated(keys, keep=False)].copy()
    audit["conflicting_measurement_rows"] = len(conflicts)
    if audit_folder is not None:
        save_dataframe(conflicts, audit_folder, "conflicting_measurements.csv")
    if not conflicts.empty:
        raise ValueError("Conflicting measurements found; review before pivoting.")

    # Reshape measurement rows into one record per area, crop and year.
    data = data.pivot(
        index=["area", "item", "year"], columns="element", values="value"
    ).reset_index()
    data = clean_column_names(data)
    measurements = ["area_harvested", "yield", "production"]
    before = len(data)
    data = remove_missing_rows(data, measurements)
    audit["incomplete_crop_records_removed"] = before - len(data)

    # Harvested area must be positive because it is used as a denominator.
    before = len(data)
    data = data.loc[data["area_harvested"].gt(0)].copy()
    audit["zero_area_records_removed"] = before - len(data)
    data = create_ratio_column(
        data, "production", "area_harvested", "productivity_ratio"
    )

    # Compare reported yield with calculated yield without modifying the source.
    review = data.copy()
    review["calculated_yield"] = review["productivity_ratio"] * 1000
    difference = (review["calculated_yield"] - review["yield"]).abs()
    denominator = review["yield"].abs()
    review["relative_difference_pct"] = (
        difference.div(denominator.where(denominator.ne(0))) * 100
    )
    flagged = review.loc[
        (review["relative_difference_pct"].gt(5))
        | (denominator.eq(0) & difference.gt(0))
    ].copy()
    audit["yield_discrepancies_flagged"] = len(flagged)
    audit["zero_production_records_retained"] = int(data["production"].eq(0).sum())
    audit["final_rows"] = len(data)

    # Save the audit separately so flagged measurements are not silently removed.
    if audit_folder is not None:
        save_dataframe(flagged, audit_folder, "yield_discrepancies.csv")
        save_dataframe(
            pd.DataFrame(list(audit.items()), columns=["check", "count"]),
            audit_folder,
            "cleaning_audit.csv",
        )

    return data[
        ["area", "item", "year", *measurements, "productivity_ratio"]
    ].reset_index(drop=True)


def main() -> None:
    """Run cleaning and save the dataset and audit reports."""
    # Keep the cleaned CSV and audit outputs separate from the original Excel
    # workbook.
    cleaned_data = clean_crop_dataset(DATA_FOLDER, OUTPUT_FOLDER / "cleaning_audit")
    cleaned_file_path = save_dataframe(
        cleaned_data, OUTPUT_FOLDER, "cleaned_crop_data.csv"
    )
    show_summary(cleaned_data, cleaned_file_path)


if __name__ == "__main__":
    main()
