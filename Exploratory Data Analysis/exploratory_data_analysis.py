import numpy as np
import pandas as pd

from pathlib import Path
from typing import Literal

# Get the main project folder.

BASE_DIR = Path(__file__).resolve().parent.parent

# Keep important file paths in one place.

INPUT_FILE = BASE_DIR / "outputs" / "analytical_crop_data.csv"

OUTPUT_FOLDER = BASE_DIR / "outputs"


# Read the CSV so the exploratory analysis uses the prepared records.
def load_data(file_path: Path) -> pd.DataFrame:
    """Read a CSV dataset."""

    # Read the CSV file.

    data = pd.read_csv(file_path)

    return data


# Write the result table to CSV for reuse in reports.
def save_data(
    data: pd.DataFrame,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    keep_index: bool = False,
) -> Path:
    """Save a dataframe as a CSV file."""

    # Create the output folder if needed.

    output_folder.mkdir(parents=True, exist_ok=True)

    # Create the complete output path.

    output_path = output_folder / file_name

    # Save the dataframe as a CSV file.

    data.to_csv(output_path, index=keep_index)

    return output_path


# Separate sections of terminal output so each result is easy to find.
def print_heading(title: str) -> None:
    """Print a simple heading."""

    # Print the title and underline.

    print("\n" + title)

    print("-" * len(title))


# Show the result in the terminal and keep a CSV copy.
def show_and_save(
    data: pd.DataFrame,
    title: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    rows_to_show: int = 15,
    keep_index: bool = False,
) -> Path:
    """Display and save a result table."""

    # Display the result heading.

    print_heading(title)

    # Display the selected number of rows.

    print(data.head(rows_to_show))

    # Save the complete result.

    output_path = save_data(
        data=data,
        file_name=file_name,
        output_folder=output_folder,
        keep_index=keep_index,
    )

    return output_path


# Summarize the size and coverage of the current dataset.
def get_dataset_info(
    dataframe: pd.DataFrame, area_column: str, item_column: str, year_column: str
) -> pd.DataFrame:
    """Create basic information about a dataset."""

    # Store basic dataset details.

    dataset_info = pd.DataFrame(
        {
            "detail": [
                "total_rows",
                "total_columns",
                "total_areas",
                "total_items",
                "start_year",
                "end_year",
            ],
            "value": [
                dataframe.shape[0],
                dataframe.shape[1],
                dataframe[area_column].nunique(),
                dataframe[item_column].nunique(),
                dataframe[year_column].min(),
                dataframe[year_column].max(),
            ],
        }
    )

    return dataset_info


# List the column types before performing calculations or encoding.
def get_column_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Find the data type of each column."""

    # Store the datatype of every column.

    type_df = pd.DataFrame(
        {"column_name": dataframe.columns, "data_type": (dataframe.dtypes.astype(str))}
    )

    return type_df


# Count missing cells so incomplete fields can be identified.
def get_missing_values(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Count missing values in each column."""

    # Count missing values.

    missing_df = dataframe.isnull().sum().reset_index()

    # Give the result columns clear names.

    missing_df.columns = ["column_name", "missing_values"]

    return missing_df


# Calculate descriptive statistics for the numeric measurements.
def get_summary_statistics(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Create basic summary statistics."""

    # Describe numeric columns.

    summary_df = dataframe.describe().reset_index()

    return summary_df


# Summarize the range and average of each requested measure.
def get_min_max_mean(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Find minimum, maximum, and mean values."""

    # Select numeric columns.

    numeric_data = dataframe.select_dtypes(include="number")

    # Store simple statistics.

    result_df = pd.DataFrame(
        {
            "column_name": numeric_data.columns,
            "minimum": (numeric_data.min().values),
            "maximum": (numeric_data.max().values),
            "mean": (numeric_data.mean().values),
        }
    )

    return result_df


# Count observations by category, keeping the requested number of groups.
def get_count_table(
    dataframe: pd.DataFrame, column_name: str, top_n: int = 10
) -> pd.DataFrame:
    """Count the most common values in a column."""

    # Count the most common values.

    count_df = dataframe[column_name].value_counts().head(top_n).reset_index()

    # Give the columns clear names.

    count_df.columns = [column_name, "record_count"]

    return count_df


# Aggregate the chosen measure and sort the grouped totals.
def get_total_table(
    dataframe: pd.DataFrame,
    group_column: str,
    value_column: str,
    top_n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Find total values for each group."""

    # Group the selected values and calculate their totals.
    total_df = dataframe.groupby(group_column)[value_column].sum().reset_index()

    # Sort the totals and keep the selected number of rows.
    total_df = total_df.sort_values(by=value_column, ascending=ascending)
    total_df = total_df.head(top_n)

    return total_df


# Summarize groups by their mean value.
def get_average_table(
    dataframe: pd.DataFrame,
    group_column: str,
    value_column: str,
    top_n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Find average values for each group."""

    # Group the selected values and calculate their averages.
    average_df = dataframe.groupby(group_column)[value_column].mean().reset_index()

    # Sort the averages and keep the selected number of rows.
    average_df = average_df.sort_values(by=value_column, ascending=ascending)
    average_df = average_df.head(top_n)

    return average_df


# Sum the selected measurement separately for each year.
def get_yearly_total(
    dataframe: pd.DataFrame, value_column: str, year_column: str = "year"
) -> pd.DataFrame:
    """Find total values for each year."""

    # Group the selected values by year and calculate totals.
    yearly_df = dataframe.groupby(year_column)[value_column].sum().reset_index()

    # Sort the result by year.
    yearly_df = yearly_df.sort_values(by=year_column)

    return yearly_df


# Average the selected measurement by year for comparison.
def get_yearly_average(
    dataframe: pd.DataFrame, value_column: str, year_column: str = "year"
) -> pd.DataFrame:
    """Find average values for each year."""

    # Group the selected values by year and calculate averages.
    yearly_df = dataframe.groupby(year_column)[value_column].mean().reset_index()

    # Sort the result by year.
    yearly_df = yearly_df.sort_values(by=year_column)

    return yearly_df


# Calculate correlations for the available numeric columns.
def get_correlation_table(
    dataframe: pd.DataFrame, selected_columns: list[str] | None = None
) -> pd.DataFrame:
    """Find correlation between numeric columns."""

    # Use selected columns when provided.

    if selected_columns is not None:

        available_columns = [
            column for column in selected_columns if column in dataframe.columns
        ]

        if not available_columns:

            raise ValueError("None of the selected columns were found.")

        numeric_data = dataframe[available_columns].select_dtypes(include="number")

    else:

        # Otherwise use every numeric column.

        numeric_data = dataframe.select_dtypes(include="number")

    # Calculate correlation values.

    correlation_df = numeric_data.corr().reset_index()

    # Give the index column a clear name.

    correlation_df = correlation_df.rename(columns={"index": "column_name"})

    return correlation_df


# Use the IQR bounds to find unusually high or low values.
def get_outlier_rows(
    dataframe: pd.DataFrame, column_name: str, iqr_multiplier: float = 1.5
) -> pd.DataFrame:
    """Find unusual values using the IQR method."""

    # Calculate the first quartile.

    first_quartile = dataframe[column_name].quantile(0.25)

    # Calculate the third quartile.

    third_quartile = dataframe[column_name].quantile(0.75)

    # Calculate the interquartile range.

    iqr = third_quartile - first_quartile

    # Calculate the lower limit.

    lower_limit = first_quartile - iqr_multiplier * iqr

    # Calculate the upper limit.

    upper_limit = third_quartile + iqr_multiplier * iqr

    # Keep rows outside the normal range.

    outlier_data = dataframe[
        (dataframe[column_name] < lower_limit) | (dataframe[column_name] > upper_limit)
    ].copy()

    return outlier_data


# Compare matching groups across the chosen start and end years.
def get_growth_table(
    dataframe: pd.DataFrame,
    group_column: str,
    value_column: str,
    year_column: str = "year",
    first_year: int | None = None,
    last_year: int | None = None,
    top_n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Compare grouped values between two years."""

    # Use the earliest year if none is provided.

    if first_year is None:

        first_year = dataframe[year_column].min()

    # Use the latest year if none is provided.

    if last_year is None:

        last_year = dataframe[year_column].max()

    # Calculate grouped values for the first year.
    first_year_data = (
        dataframe[dataframe[year_column] == first_year]
        .groupby(group_column)[value_column]
        .sum()
        .reset_index()
    )

    # Rename the first year value column.
    first_year_data = first_year_data.rename(columns={value_column: "first_year_value"})

    # Calculate grouped values for the last year.
    last_year_data = (
        dataframe[dataframe[year_column] == last_year]
        .groupby(group_column)[value_column]
        .sum()
        .reset_index()
    )

    # Rename the last year value column.
    last_year_data = last_year_data.rename(columns={value_column: "last_year_value"})

    # Join the first and last year results.

    growth_data = pd.merge(
        first_year_data, last_year_data, on=group_column, how="inner"
    )

    # Calculate the change between the years.

    growth_data["growth_value"] = (
        growth_data["last_year_value"] - growth_data["first_year_value"]
    )

    # Sort and keep the selected number of rows.

    growth_data = growth_data.sort_values("growth_value", ascending=ascending).head(
        top_n
    )

    return growth_data


# Compare each group's observations with the selected aggregate reference.
def get_expected_vs_observed(
    dataframe: pd.DataFrame,
    group_column: str,
    value_column: str,
    keep_columns: list[str] | None = None,
    aggregation: Literal["mean", "sum", "min", "max", "median"] = "mean",
) -> pd.DataFrame:
    """Compare observed values with grouped expected values."""

    # Calculate the expected value for each group.
    expected_df = (
        dataframe.groupby(group_column)[value_column].agg(aggregation).reset_index()
    )

    # Create a clear expected-value column name.
    expected_column = f"expected_{value_column}"

    # Rename the grouped value column.
    expected_df = expected_df.rename(columns={value_column: expected_column})

    # Add expected values to the original data.
    result_df = pd.merge(dataframe, expected_df, on=group_column, how="left")

    # Create a clear difference column name.
    difference_column = f"{value_column}_difference"

    # Calculate observed minus expected.
    result_df[difference_column] = result_df[value_column] - result_df[expected_column]

    # Keep selected columns when requested.
    if keep_columns is not None:
        available_columns = [
            column for column in keep_columns if column in result_df.columns
        ]

        # Add calculated columns if needed.
        if expected_column not in available_columns:
            available_columns.append(expected_column)

        if difference_column not in available_columns:
            available_columns.append(difference_column)

        result_df = result_df[available_columns]

    return result_df


# Summarize the numeric columns being compared.
def get_relationship_summary(
    dataframe: pd.DataFrame, selected_columns: list[str]
) -> pd.DataFrame:
    """Summarize selected numeric columns."""

    # Keep selected columns that exist.

    available_columns = [
        column for column in selected_columns if column in dataframe.columns
    ]

    # Stop if none of the columns exist.

    if not available_columns:

        raise ValueError("None of the selected columns were found.")

    # Keep numeric columns only.

    numeric_data = dataframe[available_columns].select_dtypes(include="number")

    # Stop if no numeric columns are available.

    if numeric_data.empty:

        raise ValueError("No numeric columns were found.")

    # Create summary statistics.

    relationship_df = numeric_data.describe().reset_index()

    return relationship_df


# Check the analytical data structure and values before using them.
def validate_dataset(data: pd.DataFrame) -> None:
    required = [
        "area",
        "item",
        "year",
        "area_harvested",
        "yield",
        "production",
        "productivity_ratio",
    ]
    if data.empty or not set(required).issubset(data.columns):
        raise ValueError("Empty dataset or missing required columns.")
    if data[required].isna().any().any():
        raise ValueError("Missing required values.")
    numeric = data[required[2:]]
    if not all(pd.api.types.is_numeric_dtype(numeric[c]) for c in numeric):
        raise ValueError("Non-numeric measurement columns.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite measurements.")
    if (numeric < 0).any().any() or (data["area_harvested"] <= 0).any():
        raise ValueError("Invalid measurement values.")
    if not (data["year"].mod(1).eq(0) & data["year"].between(1, 9999)).all():
        raise ValueError("Invalid years.")
    if data.duplicated(["area", "item", "year"]).any():
        raise ValueError("Duplicate crop records.")
    if not np.allclose(
        data["productivity_ratio"], data["production"] / data["area_harvested"]
    ):
        raise ValueError("Incorrect productivity ratios.")


# Calculate yield from total production and area, rather than averaging yields.
def get_weighted_yield(data: pd.DataFrame, group: str) -> pd.DataFrame:
    # Using the ratio of totals gives large and small harvested areas their proper
    # weights.
    result = data.groupby(group)[["production", "area_harvested"]].sum().reset_index()
    result["weighted_productivity_t_ha"] = (
        result["production"] / result["area_harvested"]
    )
    result["calculated_yield_kg_ha"] = result["weighted_productivity_t_ha"] * 1000
    return result


# Recalculate yield from the production and area measurements and flag discrepancies.
def get_yield_review(data: pd.DataFrame) -> pd.DataFrame:
    # Reported yield is preserved. The calculated figure and discrepancy are
    # additional audit information.
    result = data.copy()
    result["calculated_yield"] = result["productivity_ratio"] * 1000
    difference = (result["calculated_yield"] - result["yield"]).abs()
    denominator = result["yield"].abs()
    result["relative_difference_pct"] = (
        difference.div(denominator.where(denominator.ne(0))) * 100
    )
    return result.loc[
        result["relative_difference_pct"].gt(5) | (denominator.eq(0) & difference.gt(0))
    ].copy()


# Compare endpoint production and yield, leaving zero-baseline growth undefined.
def get_percentage_growth(data: pd.DataFrame, group: str) -> pd.DataFrame:
    # Only a meaningful earlier period and nonzero baseline can support a percentage
    # change.
    result = get_growth_table(data, group, "production", top_n=data[group].nunique())
    result["first_year"] = data["year"].min()
    result["last_year"] = data["year"].max()
    baseline = result["first_year_value"]
    result["growth_pct"] = (
        result["growth_value"].div(baseline.where(baseline.ne(0))) * 100
    )
    return result


# Calculate IQR bounds within each crop so different crop scales are not mixed.
def get_crop_outliers(data: pd.DataFrame, column: str) -> pd.DataFrame:
    # Compare records within each crop so different natural yield ranges do not
    # distort the IQR limits.
    groups = [
        get_outlier_rows(group, column)
        for _, group in data.groupby("item")
        if len(group) >= 4
    ]
    return pd.concat(groups, ignore_index=True) if groups else data.iloc[:0].copy()


# Create the weighted yield, endpoint growth, outlier and yield-review reports.
def run_additional_eda(data: pd.DataFrame, output_folder: Path) -> None:
    for group in ["year", "item", "area"]:
        save_data(
            get_weighted_yield(data, group),
            f"eda_weighted_yield_by_{group}.csv",
            output_folder,
        )
    for group in ["item", "area"]:
        save_data(
            get_percentage_growth(data, group),
            f"eda_percentage_growth_by_{group}.csv",
            output_folder,
        )
    for column in ["production", "yield", "area_harvested"]:
        save_data(
            get_crop_outliers(data, column),
            f"eda_crop_outliers_{column}.csv",
            output_folder,
        )
    save_data(get_yield_review(data), "eda_yield_discrepancies.csv", output_folder)
    save_data(
        data.loc[data["production"].eq(0)], "eda_zero_production.csv", output_folder
    )


# Create the standard exploratory analysis tables in a single run.
def run_eda(
    dataframe: pd.DataFrame, output_folder: Path = OUTPUT_FOLDER, top_n: int = 10
) -> None:
    """Run all EDA steps for the crop project."""

    # Create and save basic dataset information.

    show_and_save(
        data=get_dataset_info(
            dataframe=dataframe,
            area_column="area",
            item_column="item",
            year_column="year",
        ),
        title="Dataset Information",
        file_name="eda_dataset_information.csv",
        output_folder=output_folder,
    )

    # Create and save column data types.

    show_and_save(
        data=get_column_types(dataframe),
        title="Column Data Types",
        file_name="eda_column_data_types.csv",
        output_folder=output_folder,
    )

    # Create and save missing value counts.

    show_and_save(
        data=get_missing_values(dataframe),
        title="Missing Values",
        file_name="eda_missing_values.csv",
        output_folder=output_folder,
    )

    # Create and save summary statistics.

    show_and_save(
        data=get_summary_statistics(dataframe),
        title="Summary Statistics",
        file_name="eda_summary_statistics.csv",
        output_folder=output_folder,
    )

    # Create and save minimum, maximum, and mean values.

    show_and_save(
        data=get_min_max_mean(dataframe),
        title="Minimum Maximum Mean Values",
        file_name="eda_min_max_mean_values.csv",
        output_folder=output_folder,
    )

    # Find the most common crops.

    show_and_save(
        data=get_count_table(dataframe=dataframe, column_name="item", top_n=top_n),
        title="Crop Distribution",
        file_name="eda_crop_distribution.csv",
        output_folder=output_folder,
    )

    # Find the most common regions.

    show_and_save(
        data=get_count_table(dataframe=dataframe, column_name="area", top_n=top_n),
        title="Region Distribution",
        file_name="eda_region_distribution.csv",
        output_folder=output_folder,
    )

    # Find crops with the highest production.

    show_and_save(
        data=get_total_table(
            dataframe=dataframe,
            group_column="item",
            value_column="production",
            top_n=top_n,
        ),
        title="Top Crops By Production",
        file_name="eda_top_crops_by_production.csv",
        output_folder=output_folder,
    )

    # Find crops with the lowest production.

    show_and_save(
        data=get_total_table(
            dataframe=dataframe,
            group_column="item",
            value_column="production",
            top_n=top_n,
            ascending=True,
        ),
        title="Lowest Crops By Production",
        file_name="eda_low_crops_by_production.csv",
        output_folder=output_folder,
    )

    # Find regions with the highest production.

    show_and_save(
        data=get_total_table(
            dataframe=dataframe,
            group_column="area",
            value_column="production",
            top_n=top_n,
        ),
        title="Top Regions By Production",
        file_name="eda_top_regions_by_production.csv",
        output_folder=output_folder,
    )

    # Calculate yearly production totals.

    show_and_save(
        data=get_yearly_total(
            dataframe=dataframe, value_column="production", year_column="year"
        ),
        title="Yearly Production Trend",
        file_name="eda_yearly_production_trend.csv",
        output_folder=output_folder,
    )

    # Calculate average yield for each year.

    show_and_save(
        data=get_yearly_average(
            dataframe=dataframe, value_column="yield", year_column="year"
        ),
        title="Yearly Yield Trend",
        file_name="eda_yearly_yield_trend.csv",
        output_folder=output_folder,
    )

    # Find crops with the highest productivity.

    show_and_save(
        data=get_average_table(
            dataframe=dataframe,
            group_column="item",
            value_column="productivity_ratio",
            top_n=top_n,
        ),
        title="Top Productive Crops",
        file_name="eda_top_productive_crops.csv",
        output_folder=output_folder,
    )

    # Find regions with the highest productivity.

    show_and_save(
        data=get_average_table(
            dataframe=dataframe,
            group_column="area",
            value_column="productivity_ratio",
            top_n=top_n,
        ),
        title="Top Productive Regions",
        file_name="eda_top_productive_regions.csv",
        output_folder=output_folder,
    )

    # Calculate correlations between important columns.

    show_and_save(
        data=get_correlation_table(
            dataframe=dataframe,
            selected_columns=[
                "year",
                "area_harvested",
                "yield",
                "production",
                "productivity_ratio",
            ],
        ),
        title="Correlation Table",
        file_name="eda_correlation_table.csv",
        output_folder=output_folder,
    )

    # Summarize important agricultural measurements.

    show_and_save(
        data=get_relationship_summary(
            dataframe=dataframe,
            selected_columns=[
                "area_harvested",
                "yield",
                "production",
                "productivity_ratio",
            ],
        ),
        title="Area Yield Production Relationship",
        file_name="eda_area_yield_relationship.csv",
        output_folder=output_folder,
    )

    # Compare crop production between first and last year.

    show_and_save(
        data=get_growth_table(
            dataframe=dataframe,
            group_column="item",
            value_column="production",
            year_column="year",
            first_year=None,
            last_year=None,
            top_n=top_n,
        ),
        title="Crop Growth Analysis",
        file_name="eda_crop_growth_analysis.csv",
        output_folder=output_folder,
    )

    # Find unusual production records.

    show_and_save(
        data=get_outlier_rows(
            dataframe=dataframe, column_name="production", iqr_multiplier=1.5
        ),
        title="Production Outliers",
        file_name="eda_production_outliers.csv",
        output_folder=output_folder,
    )

    # Compare actual production with average crop production.

    show_and_save(
        data=get_expected_vs_observed(
            dataframe=dataframe,
            group_column="item",
            value_column="production",
            keep_columns=["area", "item", "year", "production"],
            aggregation="mean",
        ),
        title="Expected Vs Observed Production",
        file_name="eda_expected_vs_observed.csv",
        output_folder=output_folder,
    )

    # Display the final EDA message.

    print_heading("EDA Completed")

    print("All EDA files are saved in:", output_folder)


EXPECTED_REPORTS = (
    "eda_dataset_information.csv",
    "eda_column_data_types.csv",
    "eda_missing_values.csv",
    "eda_summary_statistics.csv",
    "eda_min_max_mean_values.csv",
    "eda_crop_distribution.csv",
    "eda_region_distribution.csv",
    "eda_top_crops_by_production.csv",
    "eda_low_crops_by_production.csv",
    "eda_top_regions_by_production.csv",
    "eda_yearly_production_trend.csv",
    "eda_yearly_yield_trend.csv",
    "eda_top_productive_crops.csv",
    "eda_top_productive_regions.csv",
    "eda_correlation_table.csv",
    "eda_area_yield_relationship.csv",
    "eda_crop_growth_analysis.csv",
    "eda_production_outliers.csv",
    "eda_expected_vs_observed.csv",
    "eda_weighted_yield_by_year.csv",
    "eda_weighted_yield_by_item.csv",
    "eda_weighted_yield_by_area.csv",
    "eda_percentage_growth_by_item.csv",
    "eda_percentage_growth_by_area.csv",
    "eda_crop_outliers_production.csv",
    "eda_crop_outliers_yield.csv",
    "eda_crop_outliers_area_harvested.csv",
    "eda_yield_discrepancies.csv",
    "eda_zero_production.csv",
)


# Compare sorted report rows and allow for small floating-point differences.
def reports_match(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
    try:
        pd.testing.assert_frame_equal(
            actual.reset_index(drop=True),
            expected.reset_index(drop=True),
            check_dtype=False,
            rtol=1e-8,
            atol=1e-8,
        )
    except AssertionError:
        return False
    return True


# Check the generated exploratory reports against independent calculations.
def verify_eda_outputs(data: pd.DataFrame, folder: Path) -> None:
    # Recompute expected values from the input instead of trusting that a report is
    # correct merely because it exists.
    checks: dict[str, bool] = {}
    validate_dataset(data)
    checks["Input dataset validation"] = True
    print_heading("EDA Report Verification")
    print(f"Dataset rows: {len(data):,}; columns: {len(data.columns)}")
    print(f"Missing values: {data.isna().sum().sum()}")
    files = {p.name for p in folder.glob("eda_*.csv")}
    checks["Expected report filenames and count"] = files == set(EXPECTED_REPORTS)
    for name in EXPECTED_REPORTS:
        path = folder / name
        size = path.stat().st_size if path.is_file() else 0
        print(f"{name}: {size:,} bytes")
        checks[f"Readable report: {name}"] = size > 0
    if not all(checks.values()):
        print_verification(checks)
        return

    # Verify weighted yields independently from the saved reports.
    for group in ["year", "item", "area"]:
        totals = data.groupby(group)[["production", "area_harvested"]].sum()
        totals["weighted_productivity_t_ha"] = totals.production / totals.area_harvested
        totals["calculated_yield_kg_ha"] = (
            1000 * totals.production / totals.area_harvested
        )
        actual = load_data(folder / f"eda_weighted_yield_by_{group}.csv")
        checks[f"Weighted yield by {group}"] = reports_match(
            actual, totals.reset_index()
        )
        if group == "year":
            print(actual.to_string(index=False))

    # Verify zero production and yield discrepancies against source records.
    zero = data[data.production == 0]
    calculated = 1000 * data["productivity_ratio"]
    difference = (calculated - data["yield"]).abs()
    percentage = 100 * difference / data["yield"].replace(0, np.nan)
    flagged = data.assign(
        calculated_yield=calculated, relative_difference_pct=percentage
    )
    flagged = flagged[(percentage > 5) | ((data["yield"] == 0) & (difference > 0))]
    checks["Zero production records"] = reports_match(
        load_data(folder / "eda_zero_production.csv"), zero
    )
    checks["Yield discrepancy records"] = reports_match(
        load_data(folder / "eda_yield_discrepancies.csv"), flagged
    )
    print(f"Zero production records: {len(zero)}")
    print(f"Yield discrepancies: {len(flagged)}")
    # Verify the analytical dataset against the cleaned source.
    cleaned_path = folder / "cleaned_crop_data.csv"
    if folder == OUTPUT_FOLDER:
        checks["Cleaned source available"] = cleaned_path.is_file()
    if cleaned_path.is_file():
        cleaned = load_data(cleaned_path)
        validate_dataset(cleaned)
        expected = cleaned.loc[cleaned["area"].ne("China")].copy()
        # Correct the country name before comparing datasets.
        expected["area"] = expected["area"].replace(
            {"C\ufffdte d'Ivoire": "Côte d'Ivoire"}
        )
        keys = ["area", "item", "year"]
        checks["Analytical source consistency"] = reports_match(
            data.sort_values(keys), expected.sort_values(keys)
        )
        checks["Analytical record count"] = len(data) == len(expected)
        checks["Geographical area count"] = (
            data["area"].nunique() == expected["area"].nunique()
        )
    checks["China aggregate exclusion"] = not bool(data["area"].eq("China").any())
    audit_path = folder / "cleaning_audit" / "cleaning_audit.csv"
    if not cleaned_path.is_file():
        checks["Cleaning audit available"] = audit_path.is_file()
        if audit_path.is_file():
            audit = load_data(audit_path).set_index("check")["count"]
            checks["Audit record count"] = audit.get("final_rows") == len(data)
            checks["Audit yield discrepancies"] = audit.get(
                "yield_discrepancies_flagged"
            ) == len(flagged)
            checks["Audit zero production"] = audit.get(
                "zero_production_records_retained"
            ) == len(zero)
    else:
        checks["Analytical zero production count"] = len(zero) == 16
    print(f"Analytical geographical areas: {data['area'].nunique()}")

    # Verify growth using independent endpoint totals.
    for group in ["item", "area"]:
        first, last = data.year.min(), data.year.max()
        a = data[data.year == first].groupby(group).production.sum()
        b = data[data.year == last].groupby(group).production.sum()
        expected = pd.concat(
            [a.rename("first_year_value"), b.rename("last_year_value")],
            axis=1,
            join="inner",
        ).reset_index()
        expected["growth_value"] = expected.last_year_value - expected.first_year_value
        expected["first_year"] = first
        expected["last_year"] = last
        expected["growth_pct"] = (
            100 * expected.growth_value / expected.first_year_value.replace(0, np.nan)
        )
        actual = load_data(folder / f"eda_percentage_growth_by_{group}.csv")
        checks[f"Growth by {group}"] = reports_match(
            actual.sort_values(group), expected.sort_values(group)
        )

    # Verify crop-specific IQR outliers using group-wise thresholds.
    for column in ["production", "yield", "area_harvested"]:
        grouped = data.groupby("item")[column]
        q1 = grouped.transform("quantile", q=0.25)
        q3 = grouped.transform("quantile", q=0.75)
        iqr = q3 - q1
        mask = (grouped.transform("size") >= 4) & (
            (data[column] < q1 - 1.5 * iqr) | (data[column] > q3 + 1.5 * iqr)
        )
        keys = ["item", "area", "year"]
        actual = load_data(folder / f"eda_crop_outliers_{column}.csv")
        checks[f"Crop outliers: {column}"] = reports_match(
            actual.sort_values(keys), data.loc[mask].sort_values(keys)
        )
    print_verification(checks)


# Print the verification results so any failed report check stands out.
def print_verification(checks: dict[str, bool]) -> None:
    print_heading("Final EDA Verification")
    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")
    print(f"{sum(checks.values())}/{len(checks)} checks passed")
    if not all(checks.values()):
        raise RuntimeError("EDA verification failed. Review the failed checks.")
    print("ALL EDA VERIFICATION CHECKS PASSED")


# Load the analytical dataset, run the EDA reports and verify their results.
def main() -> None:
    """Start the crop production EDA program."""

    # Load the analytical crop dataset.

    crop_data = load_data(INPUT_FILE)

    # Run the complete crop EDA.

    validate_dataset(crop_data)
    run_eda(dataframe=crop_data, output_folder=OUTPUT_FOLDER, top_n=10)
    run_additional_eda(crop_data, OUTPUT_FOLDER)
    verify_eda_outputs(crop_data, OUTPUT_FOLDER)


if __name__ == "__main__":

    main()
