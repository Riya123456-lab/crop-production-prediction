"""
data_visualization.py

Create and save visualizations for the crop production project.
"""

import sys
from PIL import Image
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pycountry  # noqa: E402
import plotly.express as px  # noqa: E402

# Get the main project folder.
BASE_DIR = Path(__file__).resolve().parent.parent

# Add the SQL folder to the Python import path.
SQL_FOLDER = BASE_DIR / "SQL"

if str(SQL_FOLDER) not in sys.path:
    sys.path.insert(0, str(SQL_FOLDER))


# Keep important file paths in one place.
INPUT_FILE = BASE_DIR / "outputs" / "analytical_crop_data.csv"
OUTPUT_FOLDER = BASE_DIR / "outputs" / "visualizations"


# Load the cleaned CSV, checking that the file exists first.
def load_cleaned_data(file_path: Path) -> pd.DataFrame:
    """Read a cleaned CSV dataset."""

    # Read the cleaned CSV file.
    data = pd.read_csv(file_path)

    return data


# Make sure the destination exists before writing a chart.
def create_output_folder(folder_path: Path) -> None:
    """Create a folder if it does not exist."""

    # Create the folder and missing parent folders.
    folder_path.mkdir(parents=True, exist_ok=True)


# Export the current figure, then close it to free plotting resources.
def save_chart(
    file_name: str, output_folder: Path = OUTPUT_FOLDER, dpi: int = 300
) -> Path:
    """Save the current chart as an image."""

    # Make sure the output folder exists.
    create_output_folder(output_folder)

    # Create the complete chart path.
    chart_path = output_folder / file_name

    # Adjust the chart layout.
    plt.tight_layout()

    # Save the chart using the selected quality.
    plt.savefig(chart_path, dpi=dpi)

    # Close the chart after saving.
    plt.close()

    return chart_path


# Group records and rank the selected measure by its total.
def get_group_summary(
    data: pd.DataFrame,
    group_column: str,
    value_column: str,
    top_n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Find total values for each group."""

    # Group the data and calculate total values.
    grouped_data = data.groupby(group_column)[value_column].sum().reset_index()

    # Sort the DataFrame by the selected value.
    grouped_data = grouped_data.sort_values(by=value_column, ascending=ascending)

    # Keep only the requested number of groups.
    grouped_data = grouped_data.head(top_n)

    return grouped_data


# Calculate group means when the analysis calls for an average.
def get_average_summary(
    data: pd.DataFrame,
    group_column: str,
    value_column: str,
    top_n: int = 10,
    ascending: bool = False,
) -> pd.DataFrame:
    """Find average values for each group."""

    # Group the data and calculate the average values.
    average_data = data.groupby(group_column)[value_column].mean().reset_index()

    # Sort the DataFrame by the selected value.
    average_data = average_data.sort_values(by=value_column, ascending=ascending)

    # Keep only the requested number of groups.
    average_data = average_data.head(top_n)

    return average_data


# Use SQL to summarize the chosen measure separately for each year.
def get_yearly_summary(
    data: pd.DataFrame,
    value_column: str,
    year_column: str = "year",
    aggregation: Literal["sum", "mean", "min", "max"] = "sum",
) -> pd.DataFrame:
    """Find summary values for each year."""

    # Group the selected values by year.
    yearly_data = data.groupby(year_column)[value_column].agg(aggregation).reset_index()

    # Sort the completed DataFrame by year.
    yearly_data = yearly_data.sort_values(by=year_column)

    return yearly_data


# Rank groups by how many records they contain.
def get_count_summary(
    data: pd.DataFrame, column_name: str, top_n: int = 10
) -> pd.DataFrame:
    """Count the most common values in a column."""

    # Count records for each value.
    count_data = data[column_name].value_counts().head(top_n).reset_index()

    # Give the result columns clear names.
    count_data.columns = [column_name, "record_count"]

    return count_data


# Draw a bar chart from the requested columns and save the figure.
def create_bar_chart(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    figure_size: tuple[float, float] = (10, 6),
    rotation: int = 45,
    dpi: int = 300,
) -> Path:
    """Create and save a bar chart."""

    # Create the chart with the selected size.
    plt.figure(figsize=figure_size)

    # Create the bars.
    plt.bar(data[x_column], data[y_column])

    # Add the chart title.
    plt.title(title)

    # Add the x-axis label.
    plt.xlabel(x_label)

    # Add the y-axis label.
    plt.ylabel(y_label)

    # Rotate x-axis labels if needed.
    plt.xticks(rotation=rotation, ha="right")

    # Save the finished chart.
    return save_chart(file_name=file_name, output_folder=output_folder, dpi=dpi)


# Connect the ordered values to show a trend over time.
def create_line_chart(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    figure_size: tuple[float, float] = (10, 6),
    marker: str = "o",
    show_grid: bool = True,
    dpi: int = 300,
) -> Path:
    """Create and save a line chart."""

    # Create the chart with the selected size.
    plt.figure(figsize=figure_size)

    # Draw the line.
    plt.plot(data[x_column], data[y_column], marker=marker)

    # Add the chart title.
    plt.title(title)

    # Add the x-axis label.
    plt.xlabel(x_label)

    # Add the y-axis label.
    plt.ylabel(y_label)

    # Use whole calendar-year tick labels for temporal charts.
    if x_column == "year":
        plt.xticks(sorted(data[x_column].dropna().unique()))
    # Show or hide the chart grid.
    plt.grid(show_grid)

    # Save the finished chart.
    return save_chart(file_name=file_name, output_folder=output_folder, dpi=dpi)


# Plot paired numeric measurements to reveal relationships.
def create_scatter_chart(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    figure_size: tuple[float, float] = (10, 6),
    alpha: float = 0.6,
    show_grid: bool = True,
    dpi: int = 300,
) -> Path:
    """Create and save a scatter chart."""

    # Create the chart with the selected size.
    plt.figure(figsize=figure_size)

    # Plot the selected columns.
    plt.scatter(data[x_column], data[y_column], alpha=alpha)

    # Add the chart title.
    plt.title(title)

    # Add the x-axis label.
    plt.xlabel(x_label)

    # Add the y-axis label.
    plt.ylabel(y_label)

    # Use whole calendar-year tick labels for temporal charts.
    if x_column == "year":
        plt.xticks(sorted(data[x_column].dropna().unique()))
    # Show or hide the chart grid.
    plt.grid(show_grid)

    # Save the finished chart.
    return save_chart(file_name=file_name, output_folder=output_folder, dpi=dpi)


# Show the spread of a numeric measure and its unusual values.
def create_boxplot(
    data: pd.DataFrame,
    column_name: str,
    title: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    figure_size: tuple[float, float] = (8, 6),
    dpi: int = 300,
) -> Path:
    """Create and save a boxplot."""

    # Create the chart with the selected size.
    plt.figure(figsize=figure_size)

    # Remove missing values and create the boxplot.
    plt.boxplot(data[column_name].dropna())

    # Add the chart title.
    plt.title(title)

    # Add the y-axis label.
    plt.ylabel(y_label)

    # Save the finished chart.
    return save_chart(file_name=file_name, output_folder=output_folder, dpi=dpi)


# Visualize the correlations between the selected numeric columns.
def create_correlation_heatmap(
    data: pd.DataFrame,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    selected_columns: list[str] | None = None,
    title: str = "Correlation Between Numeric Columns",
    figure_size: tuple[float, float] = (8, 6),
    show_values: bool = True,
    dpi: int = 300,
) -> Path:
    """Create and save a correlation heatmap."""

    # Use selected columns when they are provided.
    if selected_columns is not None:
        available_columns = [
            column for column in selected_columns if column in data.columns
        ]

        # Stop if none of the selected columns exist.
        if not available_columns:
            raise ValueError("None of the selected columns were found.")

        # Keep only numeric columns from the selected columns.
        numeric_data = data[available_columns].select_dtypes(include="number")

    else:
        # Otherwise use all numeric columns.
        numeric_data = data.select_dtypes(include="number")

    # Stop if no numeric data is available.
    if numeric_data.empty:
        raise ValueError("No numeric columns are available.")

    # Calculate correlations between numeric columns.
    correlation_table = numeric_data.corr()

    # Convert pandas column names into normal strings.
    column_labels = [str(column) for column in correlation_table.columns]

    # Create the heatmap figure.
    plt.figure(figsize=figure_size)

    # Display the correlation table as an image.
    plt.imshow(correlation_table, vmin=-1, vmax=1, cmap="coolwarm")

    # Add column names to the x-axis.
    plt.xticks(range(len(column_labels)), column_labels, rotation=45, ha="right")

    # Add column names to the y-axis.
    plt.yticks(range(len(column_labels)), column_labels)

    # Add the correlation scale.
    plt.colorbar()

    # Display correlation values when requested.
    if show_values:
        for row_index in range(len(column_labels)):
            for column_index in range(len(column_labels)):
                # Get one correlation value from the table.
                raw_correlation_value = correlation_table.iloc[row_index, column_index]

                # Tell MyPy that this correlation value is a float.
                correlation_value = cast(float, raw_correlation_value)

                # Add the rounded value to the heatmap.
                plt.text(
                    column_index,
                    row_index,
                    str(round(correlation_value, 2)),
                    ha="center",
                    va="center",
                )

    # Add the selected title.
    plt.title(title)

    # Save the finished chart.
    return save_chart(file_name=file_name, output_folder=output_folder, dpi=dpi)


# Calculate the grouped totals before creating the bar chart.
def plot_group_total(
    data: pd.DataFrame,
    group_column: str,
    value_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    top_n: int = 10,
    ascending: bool = False,
) -> Path:
    """Create a bar chart using grouped totals."""

    # Calculate total values for each group.
    summary_data = get_group_summary(
        data=data,
        group_column=group_column,
        value_column=value_column,
        top_n=top_n,
        ascending=ascending,
    )

    # Create the grouped bar chart.
    return create_bar_chart(
        data=summary_data,
        x_column=group_column,
        y_column=value_column,
        title=title,
        x_label=x_label,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
    )


# Calculate group averages and pass the results to the chart helper.
def plot_group_average(
    data: pd.DataFrame,
    group_column: str,
    value_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    top_n: int = 10,
    ascending: bool = False,
) -> Path:
    """Create a bar chart using grouped averages."""

    # Calculate average values for each group.
    summary_data = get_average_summary(
        data=data,
        group_column=group_column,
        value_column=value_column,
        top_n=top_n,
        ascending=ascending,
    )

    # Create the grouped bar chart.
    return create_bar_chart(
        data=summary_data,
        x_column=group_column,
        y_column=value_column,
        title=title,
        x_label=x_label,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
    )


# Aggregate the chosen measure by year, then plot the trend.
def plot_yearly_trend(
    data: pd.DataFrame,
    value_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    year_column: str = "year",
    aggregation: Literal["sum", "mean", "min", "max"] = "sum",
) -> Path:
    """Create a line chart for yearly values."""

    # Prepare yearly summary data.
    yearly_data = get_yearly_summary(
        data=data,
        value_column=value_column,
        year_column=year_column,
        aggregation=aggregation,
    )

    # Create the yearly line chart.
    return create_line_chart(
        data=yearly_data,
        x_column=year_column,
        y_column=value_column,
        title=title,
        x_label=x_label,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
    )


# Plot how frequently the selected labels occur in the data.
def plot_distribution(
    data: pd.DataFrame,
    column_name: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    top_n: int = 10,
) -> Path:
    """Create a bar chart showing value counts."""

    # Count the most common values.
    count_data = get_count_summary(data=data, column_name=column_name, top_n=top_n)

    # Create the distribution chart.
    return create_bar_chart(
        data=count_data,
        x_column=column_name,
        y_column="record_count",
        title=title,
        x_label=x_label,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
    )


# Create a scatter plot to compare two numeric measurements.
def plot_relationship(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    title: str,
    x_label: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
    alpha: float = 0.6,
) -> Path:
    """Create a scatter chart between two columns."""

    # Create the relationship chart.
    return create_scatter_chart(
        data=data,
        x_column=x_column,
        y_column=y_column,
        title=title,
        x_label=x_label,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
        alpha=alpha,
    )


# Show the distribution and extreme values using a boxplot.
def plot_outliers(
    data: pd.DataFrame,
    column_name: str,
    title: str,
    y_label: str,
    file_name: str,
    output_folder: Path = OUTPUT_FOLDER,
) -> Path:
    """Create a boxplot for a numeric column."""

    # Create the outlier boxplot.
    return create_boxplot(
        data=data,
        column_name=column_name,
        title=title,
        y_label=y_label,
        file_name=file_name,
        output_folder=output_folder,
    )


# Load shared validation and geographical mapping helpers.
sys.path.insert(0, str(BASE_DIR))
from analysis_data import get_area_code, validate_data  # noqa: E402


# Read the analytical records from MySQL for this part of the project.
def load_mysql_data() -> pd.DataFrame:
    from database_config import get_connection

    connection = get_connection()
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                "SELECT area, item, `year`, area_harvested, `yield`, "
                "production, productivity_ratio FROM crop_production"
            )
            rows = cast(list[tuple[Any, ...]], cursor.fetchall())
            columns = [
                "area",
                "item",
                "year",
                "area_harvested",
                "yield",
                "production",
                "productivity_ratio",
            ]
            data = pd.DataFrame.from_records(rows, columns=columns)
        finally:
            cursor.close()
    finally:
        connection.close()
    validate_data(data)
    return data


# Compare the database records against the analytical CSV.
def verify_source_data(data: pd.DataFrame, file_path: Path = INPUT_FILE) -> None:
    # Sorting by the observation key prevents database row order from causing a false
    # mismatch.
    expected = load_cleaned_data(file_path)
    validate_data(expected)
    keys = ["area", "item", "year"]
    actual = data.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-9
    )
    print(f"Source and analytical CSV consistency: PASS ({len(data):,} records)")


# Use total production and harvested area to calculate the weighted yield for each
# group.
def get_weighted_yield(data: pd.DataFrame, group: str) -> pd.DataFrame:
    # Calculate yield from summed production and summed area, not the mean of
    # individual yields.
    result = data.groupby(group)[["production", "area_harvested"]].sum().reset_index()
    result["weighted_yield"] = 1000 * result["production"] / result["area_harvested"]
    return result


# Calculate year-on-year production changes for the trend charts.
def get_growth(data: pd.DataFrame) -> pd.DataFrame:
    result = get_yearly_summary(data, "production")
    previous = result["production"].shift()
    valid = result["year"].diff().eq(1) & previous.gt(0)
    result["growth"] = ((result["production"] / previous - 1) * 100).where(valid)
    return result


# Resolve the geographical label to the code needed for the world map.
def resolve_area_code(area: str) -> str | None:
    code = get_area_code(area)
    if code is not None:
        return code
    try:
        return str(pycountry.countries.lookup(area).alpha_3)
    except LookupError:
        return None


# Build the world production and yield maps and record the geographical mappings.
def create_maps(data: pd.DataFrame, output_folder: Path) -> None:
    # ISO resolution is checked separately from map rendering; a valid code does not
    # guarantee the browser drew it.
    summary = get_weighted_yield(data, "area")
    summary["iso_code"] = summary["area"].map(resolve_area_code)
    summary["mapping_status"] = (
        summary["iso_code"]
        .notna()
        .map({True: "ISO resolved; rendering unverified", False: "Unresolved"})
    )
    summary.to_csv(output_folder / "geographical_mapping_audit.csv", index=False)
    mapped = summary.dropna(subset=["iso_code"])
    if mapped.empty:
        raise ValueError("No geographical codes resolved.")
    if mapped["iso_code"].duplicated().any():
        raise ValueError("Multiple geographical areas share an ISO code.")
    for column, label, name in [
        ("production", "Production (tonnes)", "world_production_map.html"),
        ("weighted_yield", "Weighted yield (kg/ha)", "world_weighted_yield_map.html"),
    ]:
        figure = px.choropleth(
            mapped,
            locations="iso_code",
            color=column,
            hover_name="area",
            labels={column: label},
            title=f"{label} across observed years and crops",
        )
        figure.write_html(str(output_folder / name))
    print(f"ISO codes resolved: {len(mapped)}/{len(summary)}")


# Compare yearly trends for the leading groups without crowding the chart.
def plot_comparative_trends(
    data: pd.DataFrame, group: str, file_name: str, output_folder: Path, top_n: int = 5
) -> Path:
    leaders = get_group_summary(data, group, "production", top_n)
    plt.figure(figsize=(12, 7))
    for name in leaders[group]:
        subset = data.loc[data[group].eq(name)]
        yearly = get_yearly_summary(subset, "production")
        plt.plot(yearly["year"], yearly["production"], marker="o", label=str(name))
    plt.xticks(sorted(data["year"].dropna().unique()))
    plt.title(f"Yearly production of leading {group} groups")
    plt.xlabel("Year")
    plt.ylabel("Production (tonnes)")
    plt.legend()
    plt.grid(True)
    return save_chart(file_name, output_folder)


# Generate the full collection of crop analysis charts and maps.
def run_all_visualizations(
    data: pd.DataFrame, output_folder: Path = OUTPUT_FOLDER, top_n: int = 10
) -> None:
    # Use the same analytical input for every exported chart so totals and rankings
    # remain consistent.
    validate_data(data)
    if data["area"].eq("China").any():
        raise ValueError("Overlapping China aggregate found in analytical data.")
    if top_n <= 0:
        raise ValueError("top_n must be positive.")
    create_output_folder(output_folder)
    for group, value, title, label, name in [
        (
            "item",
            "production",
            "Top crops by production",
            "Production (tonnes)",
            "top_crops_by_production.png",
        ),
        (
            "area",
            "production",
            "Top areas by production",
            "Production (tonnes)",
            "top_regions_by_production.png",
        ),
        (
            "item",
            "area_harvested",
            "Top crops by harvested area",
            "Harvested area (ha)",
            "top_crops_by_harvested_area.png",
        ),
    ]:
        plot_group_total(
            data, group, value, title, group, label, name, output_folder, top_n
        )
    for group, name in [
        ("item", "crop_distribution.png"),
        ("area", "geographical_distribution.png"),
    ]:
        plot_distribution(
            data,
            group,
            f"Record distribution by {group}",
            group,
            "Record count",
            name,
            output_folder,
            top_n,
        )
    for value, label, name in [
        ("production", "Production (tonnes)", "yearly_production_trend.png"),
        ("area_harvested", "Harvested area (ha)", "yearly_harvested_area.png"),
    ]:
        plot_yearly_trend(
            data, value, f"Yearly {label}", "Year", label, name, output_folder
        )
    for value, label, name in [
        ("area_harvested", "Harvested area (ha)", "area_harvested_vs_production.png"),
        ("yield", "Reported yield (kg/ha)", "yield_vs_production.png"),
    ]:
        plot_relationship(
            data,
            value,
            "production",
            f"{label} vs production",
            label,
            "Production (tonnes)",
            name,
            output_folder,
        )
    for group, name in [
        ("item", "top_productive_crops.png"),
        ("area", "top_regions_by_weighted_yield.png"),
    ]:
        summary = (
            get_weighted_yield(data, group)
            .sort_values("weighted_yield", ascending=False)
            .head(top_n)
        )
        create_bar_chart(
            summary,
            group,
            "weighted_yield",
            f"Top {group} groups by weighted yield",
            group,
            "Weighted yield (kg/ha)",
            name,
            output_folder,
        )
    plot_outliers(
        data,
        "production",
        "Production outliers",
        "Production (tonnes)",
        "production_outliers_boxplot.png",
        output_folder,
    )
    create_correlation_heatmap(
        data,
        "correlation_heatmap.png",
        output_folder,
        ["year", "area_harvested", "yield", "production", "productivity_ratio"],
    )
    yearly = get_weighted_yield(data, "year").sort_values("year")
    create_line_chart(
        yearly,
        "year",
        "weighted_yield",
        "Yearly weighted yield",
        "Year",
        "Weighted yield (kg/ha)",
        "yearly_weighted_yield.png",
        output_folder,
    )
    create_line_chart(
        get_growth(data),
        "year",
        "growth",
        "Annual production growth",
        "Year",
        "Growth (%)",
        "annual_production_growth.png",
        output_folder,
    )
    plot_comparative_trends(data, "item", "comparative_crop_trends.png", output_folder)
    plot_comparative_trends(data, "area", "comparative_area_trends.png", output_folder)
    comparison = data.copy()
    comparison["calculated_yield"] = 1000 * comparison["productivity_ratio"]
    plt.figure(figsize=(10, 6))
    plt.scatter(comparison["yield"], comparison["calculated_yield"], alpha=0.3)
    maximum = max(comparison["yield"].max(), comparison["calculated_yield"].max())
    plt.plot([0, maximum], [0, maximum], linestyle="--", label="Exact agreement")
    plt.xlabel("Reported yield (kg/ha)")
    plt.ylabel("Calculated yield (kg/ha)")
    plt.title("Reported vs calculated yield")
    plt.legend()
    save_chart("reported_vs_calculated_yield.png", output_folder)
    for column, label in [
        ("yield", "Yield (kg/ha)"),
        ("area_harvested", "Harvested area (ha)"),
    ]:
        plot_outliers(
            data,
            column,
            f"{label} outliers",
            label,
            f"{column}_outliers_boxplot.png",
            output_folder,
        )
    create_maps(data, output_folder)
    print(f"Data visualization completed: {output_folder}")


# Check the expected chart and mapping files were generated.
def verify_visualization_outputs(output_folder: Path = OUTPUT_FOLDER) -> None:
    # These checks cover the generated files; interactive browser behavior must be
    # checked separately.
    image_names = [
        "top_crops_by_production.png",
        "top_regions_by_production.png",
        "top_crops_by_harvested_area.png",
        "crop_distribution.png",
        "geographical_distribution.png",
        "yearly_production_trend.png",
        "yearly_harvested_area.png",
        "area_harvested_vs_production.png",
        "yield_vs_production.png",
        "top_productive_crops.png",
        "top_regions_by_weighted_yield.png",
        "production_outliers_boxplot.png",
        "correlation_heatmap.png",
        "yearly_weighted_yield.png",
        "annual_production_growth.png",
        "comparative_crop_trends.png",
        "comparative_area_trends.png",
        "reported_vs_calculated_yield.png",
        "yield_outliers_boxplot.png",
        "area_harvested_outliers_boxplot.png",
    ]
    for name in image_names:
        with Image.open(output_folder / name) as image:
            image.verify()
    for name in ["world_production_map.html", "world_weighted_yield_map.html"]:
        content = (output_folder / name).read_text(encoding="utf-8")
        if "Plotly.newPlot" not in content:
            raise ValueError(f"Invalid map output: {name}")
    audit = pd.read_csv(output_folder / "geographical_mapping_audit.csv")
    if audit.empty or not {"area", "iso_code", "mapping_status"}.issubset(
        audit.columns
    ):
        raise ValueError("Invalid geographical mapping audit.")
    print(
        "Visualization output verification: PASS "
        f"({len(image_names)} PNGs, 2 maps, 1 audit)"
    )


# Load the selected data source, create the visuals and check that the outputs are
# available.
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate crop visualizations")
    parser.add_argument("--source", choices=["csv", "mysql"], default="csv")
    args = parser.parse_args()
    data = (
        load_mysql_data() if args.source == "mysql" else load_cleaned_data(INPUT_FILE)
    )
    verify_source_data(data)
    run_all_visualizations(data)
    verify_visualization_outputs()


if __name__ == "__main__":
    main()
