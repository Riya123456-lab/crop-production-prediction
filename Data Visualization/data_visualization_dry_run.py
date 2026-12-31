"""
data_visualization_dry_run.py

Small dry run for data_visualization.py.

This file uses five fake crop records where the expected
summary results can be calculated manually.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import pandas as pd

from data_visualization import (
    create_bar_chart,
    get_weighted_yield,
    get_growth,
    resolve_area_code,
    run_all_visualizations,
    create_boxplot,
    create_correlation_heatmap,
    create_line_chart,
    create_output_folder,
    create_scatter_chart,
    get_average_summary,
    get_count_summary,
    get_group_summary,
    get_yearly_summary,
    plot_distribution,
    plot_group_average,
    plot_group_total,
    plot_outliers,
    plot_relationship,
    plot_yearly_trend,
)


def create_dummy_data() -> pd.DataFrame:
    """Create five simple crop records for testing."""

    # Repeated crop labels and years give predictable groups while keeping the sample
    # easy to inspect.
    dummy_data = pd.DataFrame(
        {
            "area": ["India", "India", "Malaysia", "Malaysia", "Australia"],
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
    """Compare an actual value with an expected value."""

    assert actual_value == expected_value, (
        f"{test_name} failed: "
        f"expected {expected_value}, "
        f"but received {actual_value}"
    )

    print(f"PASS: {test_name}")


def check_chart(chart_path: Path, test_name: str) -> None:
    """Check that a chart exists and is not empty."""

    # A nonempty file is a basic export check, not a guarantee that all its labels and
    # values are correct.
    assert chart_path.exists(), f"{test_name} failed: " "chart file was not created."

    assert chart_path.stat().st_size > 0, f"{test_name} failed: " "chart file is empty."

    print(f"PASS: {test_name}")


def test_group_summary(data: pd.DataFrame) -> None:
    """Check grouped production totals."""

    # Wheat and rice occur more than once, so check their totals rather than
    # individual observations.
    result = get_group_summary(
        data=data,
        group_column="item",
        value_column="production",
        top_n=10,
        ascending=False,
    )

    wheat_value = float(result.loc[result["item"] == "Wheat", "production"].iloc[0])

    rice_value = float(result.loc[result["item"] == "Rice", "production"].iloc[0])

    # Wheat = 10 + 30 + 50 = 90.
    check_value(wheat_value, 90.0, "Wheat total production")

    # Rice = 20 + 40 = 60.
    check_value(rice_value, 60.0, "Rice total production")


def test_average_summary(data: pd.DataFrame) -> None:
    """Check grouped average values."""

    result = get_average_summary(
        data=data,
        group_column="item",
        value_column="productivity_ratio",
        top_n=10,
        ascending=False,
    )

    wheat_value = float(
        result.loc[result["item"] == "Wheat", "productivity_ratio"].iloc[0]
    )

    rice_value = float(
        result.loc[result["item"] == "Rice", "productivity_ratio"].iloc[0]
    )

    # Wheat average ratio = 1.
    check_value(wheat_value, 1.0, "Wheat average productivity")

    # Rice average ratio = 1.
    check_value(rice_value, 1.0, "Rice average productivity")


def test_yearly_summary(data: pd.DataFrame) -> None:
    """Check yearly production totals."""

    # The first two records are from 2020 and the remaining three from 2021.
    result = get_yearly_summary(
        data=data, value_column="production", year_column="year", aggregation="sum"
    )

    year_2020 = float(result.loc[result["year"] == 2020, "production"].iloc[0])

    year_2021 = float(result.loc[result["year"] == 2021, "production"].iloc[0])

    # 2020 = 10 + 20 = 30.
    check_value(year_2020, 30.0, "2020 total production")

    # 2021 = 30 + 40 + 50 = 120.
    check_value(year_2021, 120.0, "2021 total production")


def test_count_summary(data: pd.DataFrame) -> None:
    """Check crop occurrence counts."""

    result = get_count_summary(data=data, column_name="item", top_n=10)

    wheat_count = int(result.loc[result["item"] == "Wheat", "record_count"].iloc[0])

    rice_count = int(result.loc[result["item"] == "Rice", "record_count"].iloc[0])

    check_value(wheat_count, 3, "Wheat record count")

    check_value(rice_count, 2, "Rice record count")


def test_bar_chart(data: pd.DataFrame, output_folder: Path) -> None:
    """Check creation of a bar chart."""

    summary_data = get_group_summary(
        data=data, group_column="item", value_column="production"
    )

    chart_path = create_bar_chart(
        data=summary_data,
        x_column="item",
        y_column="production",
        title="Dry Run Bar Chart",
        x_label="Crop",
        y_label="Production",
        file_name="dry_run_bar.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Bar chart")


def test_line_chart(data: pd.DataFrame, output_folder: Path) -> None:
    """Check creation of a line chart."""

    yearly_data = get_yearly_summary(
        data=data, value_column="production", year_column="year", aggregation="sum"
    )

    chart_path = create_line_chart(
        data=yearly_data,
        x_column="year",
        y_column="production",
        title="Dry Run Line Chart",
        x_label="Year",
        y_label="Production",
        file_name="dry_run_line.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Line chart")


def test_scatter_chart(data: pd.DataFrame, output_folder: Path) -> None:
    """Check creation of a scatter chart."""

    chart_path = create_scatter_chart(
        data=data,
        x_column="area_harvested",
        y_column="production",
        title="Dry Run Scatter Chart",
        x_label="Area Harvested",
        y_label="Production",
        file_name="dry_run_scatter.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Scatter chart")


def test_boxplot(data: pd.DataFrame, output_folder: Path) -> None:
    """Check creation of a boxplot."""

    chart_path = create_boxplot(
        data=data,
        column_name="production",
        title="Dry Run Boxplot",
        y_label="Production",
        file_name="dry_run_boxplot.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Boxplot")


def test_correlation_heatmap(data: pd.DataFrame, output_folder: Path) -> None:
    """Check creation of the correlation heatmap."""

    # Exercise the plot with selected numeric columns; crop names should not enter the
    # correlation calculation.
    chart_path = create_correlation_heatmap(
        data=data,
        file_name="dry_run_heatmap.png",
        output_folder=output_folder,
        selected_columns=[
            "year",
            "area_harvested",
            "yield",
            "production",
            "productivity_ratio",
        ],
        title="Dry Run Correlation Heatmap",
    )

    check_chart(chart_path, "Correlation heatmap")


def test_group_total_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the grouped-total plotting function."""

    chart_path = plot_group_total(
        data=data,
        group_column="item",
        value_column="production",
        title="Grouped Production",
        x_label="Crop",
        y_label="Production",
        file_name="dry_run_group_total.png",
        output_folder=output_folder,
        top_n=10,
    )

    check_chart(chart_path, "Grouped-total wrapper")


def test_group_average_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the grouped-average plotting function."""

    chart_path = plot_group_average(
        data=data,
        group_column="item",
        value_column="productivity_ratio",
        title="Average Productivity",
        x_label="Crop",
        y_label="Productivity Ratio",
        file_name="dry_run_group_average.png",
        output_folder=output_folder,
        top_n=10,
    )

    check_chart(chart_path, "Grouped-average wrapper")


def test_yearly_trend_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the yearly-trend plotting function."""

    chart_path = plot_yearly_trend(
        data=data,
        value_column="production",
        title="Production Trend",
        x_label="Year",
        y_label="Production",
        file_name="dry_run_yearly_trend.png",
        output_folder=output_folder,
        year_column="year",
        aggregation="sum",
    )

    check_chart(chart_path, "Yearly-trend wrapper")


def test_distribution_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the distribution plotting function."""

    chart_path = plot_distribution(
        data=data,
        column_name="item",
        title="Crop Distribution",
        x_label="Crop",
        y_label="Count",
        file_name="dry_run_distribution.png",
        output_folder=output_folder,
        top_n=10,
    )

    check_chart(chart_path, "Distribution wrapper")


def test_relationship_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the relationship plotting function."""

    chart_path = plot_relationship(
        data=data,
        x_column="yield",
        y_column="production",
        title="Yield vs Production",
        x_label="Yield",
        y_label="Production",
        file_name="dry_run_relationship.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Relationship wrapper")


def test_outlier_wrapper(data: pd.DataFrame, output_folder: Path) -> None:
    """Check the outlier plotting function."""

    chart_path = plot_outliers(
        data=data,
        column_name="production",
        title="Production Outliers",
        y_label="Production",
        file_name="dry_run_outliers.png",
        output_folder=output_folder,
    )

    check_chart(chart_path, "Outlier wrapper")


# Exercise the weighted-yield, growth, maps and comparative chart outputs.
def test_upgraded_visualizations(data: pd.DataFrame) -> None:
    # Change only a copy of the dummy data to make the weighted-yield test more
    # discriminating.
    sample = data.copy()
    sample.loc[0, "production"] = 20.0
    sample.loc[0, "productivity_ratio"] = 2.0
    weighted = get_weighted_yield(sample, "item").set_index("item")
    wheat_yield = float(str(weighted.loc["Wheat", "weighted_yield"]))
    assert abs(wheat_yield - 100000 / 90) < 1e-8
    check_value(
        float(str(weighted.loc["Rice", "weighted_yield"])),
        1000.0,
        "Rice weighted yield",
    )
    growth = get_growth(data)
    assert pd.isna(growth.iloc[0]["growth"])
    check_value(float(growth.iloc[1]["growth"]), 300.0, "Annual growth")
    gap = data.copy()
    gap.loc[gap["year"].eq(2021), "year"] = 2022
    assert get_growth(gap)["growth"].isna().all()
    for area, code in [
        ("India", "IND"),
        ("Malaysia", "MYS"),
        ("Australia", "AUS"),
        ("China, mainland", "CHN"),
    ]:
        check_value(resolve_area_code(area), code, f"ISO code: {area}")
    check_value(resolve_area_code("Not a real country"), None, "Unknown area")
    with TemporaryDirectory() as folder:
        output = Path(folder)
        run_all_visualizations(sample, output)
        for extension, count in [("png", 20), ("html", 2), ("csv", 1)]:
            files = list(output.glob(f"*.{extension}"))
            check_value(len(files), count, f"{extension} output count")
            for path in files:
                check_chart(path, path.name)
                if extension == "png":
                    with Image.open(path) as image:
                        image.verify()
                elif extension == "html":
                    assert "Plotly.newPlot" in path.read_text(encoding="utf-8")
        # Verify the two new outlier charts individually.
        for file_name in (
            "yield_outliers_boxplot.png",
            "area_harvested_outliers_boxplot.png",
        ):
            chart_path = output / file_name
            check_chart(chart_path, f"New outlier chart: {file_name}")
            with Image.open(chart_path) as image:
                check_value(image.format, "PNG", f"PNG format: {file_name}")
                image.verify()
        audit = pd.read_csv(output / "geographical_mapping_audit.csv")
        check_value(set(audit["iso_code"]), {"IND", "MYS", "AUS"}, "Audit ISO codes")
        check_value(float(audit["production"].sum()), 160.0, "Audit production total")
        for invalid in [
            sample.iloc[0:0],
            sample.drop(columns="yield"),
            pd.concat([sample, sample]),
            sample.assign(productivity_ratio=-1),
            sample.assign(area="China"),
        ]:
            try:
                run_all_visualizations(invalid, output)
            except ValueError:
                print("PASS: Invalid input rejected")
            else:
                raise AssertionError("Invalid input accepted")


# Execute the controlled checks and report their results in the terminal.
def run_dry_run() -> None:
    """Run the complete visualization dry run."""

    print("=" * 60)

    print("DATA VISUALIZATION DRY RUN")

    print("=" * 60)

    # Create the known five-row dataset.
    dummy_data = create_dummy_data()

    print("\nDummy dataset:")

    print(dummy_data)

    # Keep dry-run charts separate from real charts.
    output_folder = Path(__file__).resolve().parent / "dry_run_output"

    create_output_folder(output_folder)

    # Check calculations with manually known answers.
    test_group_summary(dummy_data)

    test_average_summary(dummy_data)

    test_yearly_summary(dummy_data)

    test_count_summary(dummy_data)

    # Check individual chart functions.
    test_bar_chart(dummy_data, output_folder)

    test_line_chart(dummy_data, output_folder)

    test_scatter_chart(dummy_data, output_folder)

    test_boxplot(dummy_data, output_folder)

    test_correlation_heatmap(dummy_data, output_folder)

    # Check reusable wrapper functions.
    test_group_total_wrapper(dummy_data, output_folder)

    test_group_average_wrapper(dummy_data, output_folder)

    test_yearly_trend_wrapper(dummy_data, output_folder)

    test_distribution_wrapper(dummy_data, output_folder)

    test_relationship_wrapper(dummy_data, output_folder)

    test_outlier_wrapper(dummy_data, output_folder)

    test_upgraded_visualizations(dummy_data)

    print("\n" + "=" * 60)

    print("ALL DATA VISUALIZATION DRY-RUN TESTS PASSED")

    print("=" * 60)


# Start the controlled dry run when this script is executed directly.
def main() -> None:
    """Start the visualization dry run."""

    run_dry_run()


# Start the dry run only when this file is run directly.
if __name__ == "__main__":
    main()
