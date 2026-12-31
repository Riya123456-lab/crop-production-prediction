"""
dry_run_eda.py

Simple dry-run tests for exploratory_data_analysis.py.

This file uses a small sample dataset so the EDA functions
can be checked without using the complete crop dataset.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from exploratory_data_analysis import (
    get_average_table,
    get_weighted_yield,
    get_yield_review,
    get_percentage_growth,
    get_crop_outliers,
    validate_dataset,
    run_eda,
    run_additional_eda,
    verify_eda_outputs,
    get_column_types,
    get_correlation_table,
    get_count_table,
    get_dataset_info,
    get_expected_vs_observed,
    get_growth_table,
    get_min_max_mean,
    get_missing_values,
    get_outlier_rows,
    get_relationship_summary,
    get_summary_statistics,
    get_total_table,
    get_yearly_average,
    get_yearly_total,
    load_data,
    save_data,
    show_and_save,
)


# Build a controlled set of crop records for the checks below.
def create_sample_data() -> pd.DataFrame:
    """Create a small crop dataset with known values."""

    # The same area and crop appear across years, giving known counts, totals and
    # averages.
    sample_data = pd.DataFrame(
        {
            "area": ["India", "India", "Malaysia", "Malaysia", "India"],
            "item": ["Wheat", "Rice", "Wheat", "Rice", "Wheat"],
            "year": [2020, 2020, 2021, 2021, 2021],
            "area_harvested": [10.0, 20.0, 30.0, 40.0, 50.0],
            "yield": [1000.0, 1000.0, 1000.0, 1000.0, 1000.0],
            "production": [10.0, 20.0, 30.0, 40.0, 50.0],
            "productivity_ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )

    return sample_data


# Allow for small floating-point differences when comparing numeric results.
def check_close(
    actual_value: float,
    expected_value: float,
    message: str,
    tolerance: float = 0.000001,
) -> None:
    """Check that two numeric values are approximately equal."""

    # Use a tolerance for floating-point calculations instead of demanding binary
    # equality.
    difference = abs(actual_value - expected_value)

    assert difference <= tolerance, (
        f"{message}: expected {expected_value}, " f"but received {actual_value}"
    )


def test_load_and_save(sample_data: pd.DataFrame) -> None:
    """Test CSV saving and loading."""

    # Temporary files keep this exercise separate from the real analytical CSV.
    with TemporaryDirectory() as temporary_folder:
        folder_path = Path(temporary_folder)

        saved_path = save_data(
            data=sample_data,
            file_name="sample_crop_data.csv",
            output_folder=folder_path,
            keep_index=False,
        )

        assert saved_path.exists()

        loaded_data = load_data(saved_path)

        assert len(loaded_data) == len(sample_data)

        assert list(loaded_data.columns) == list(sample_data.columns)

    print("PASS: load_data and save_data")


def test_dataset_info(sample_data: pd.DataFrame) -> None:
    """Test dataset information calculations."""

    result = get_dataset_info(
        dataframe=sample_data,
        area_column="area",
        item_column="item",
        year_column="year",
    )

    result_values = dict(zip(result["detail"], result["value"]))

    assert result_values["total_rows"] == 5
    assert result_values["total_columns"] == 7
    assert result_values["total_areas"] == 2
    assert result_values["total_items"] == 2
    assert result_values["start_year"] == 2020
    assert result_values["end_year"] == 2021

    print("PASS: get_dataset_info")


def test_column_types(sample_data: pd.DataFrame) -> None:
    """Test column datatype information."""

    result = get_column_types(sample_data)

    assert len(result) == len(sample_data.columns)

    assert "column_name" in result.columns
    assert "data_type" in result.columns

    print("PASS: get_column_types")


# Check rejection of missing required crop values.
def test_missing_values(sample_data: pd.DataFrame) -> None:
    """Test missing-value calculations."""

    data_with_missing = sample_data.copy()

    data_with_missing.loc[0, "production"] = None

    result = get_missing_values(data_with_missing)

    production_row = result[result["column_name"] == "production"]

    missing_count = int(production_row["missing_values"].iloc[0])

    assert missing_count == 1

    print("PASS: get_missing_values")


def test_summary_statistics(sample_data: pd.DataFrame) -> None:
    """Test general summary statistics."""

    result = get_summary_statistics(sample_data)

    assert not result.empty

    assert "production" in result.columns

    print("PASS: get_summary_statistics")


def test_min_max_mean(sample_data: pd.DataFrame) -> None:
    """Test minimum, maximum, and mean calculations."""

    result = get_min_max_mean(sample_data)

    production_row = result[result["column_name"] == "production"]

    minimum = float(production_row["minimum"].iloc[0])

    maximum = float(production_row["maximum"].iloc[0])

    mean_value = float(production_row["mean"].iloc[0])

    check_close(minimum, 10.0, "Production minimum")

    check_close(maximum, 50.0, "Production maximum")

    check_close(mean_value, 30.0, "Production mean")

    print("PASS: get_min_max_mean")


def test_count_table(sample_data: pd.DataFrame) -> None:
    """Test grouped record counts."""

    result = get_count_table(dataframe=sample_data, column_name="item", top_n=10)

    wheat_row = result[result["item"] == "Wheat"]

    rice_row = result[result["item"] == "Rice"]

    wheat_count = int(wheat_row["record_count"].iloc[0])

    rice_count = int(rice_row["record_count"].iloc[0])

    assert wheat_count == 3
    assert rice_count == 2

    print("PASS: get_count_table")


def test_total_table(sample_data: pd.DataFrame) -> None:
    """Test grouped total calculations."""

    result = get_total_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        top_n=10,
        ascending=False,
    )

    wheat_total = float(result.loc[result["item"] == "Wheat", "production"].iloc[0])

    rice_total = float(result.loc[result["item"] == "Rice", "production"].iloc[0])

    check_close(wheat_total, 90.0, "Wheat production total")

    check_close(rice_total, 60.0, "Rice production total")

    print("PASS: get_total_table")


def test_average_table(sample_data: pd.DataFrame) -> None:
    """Test grouped average calculations."""

    result = get_average_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        top_n=10,
        ascending=False,
    )

    wheat_average = float(result.loc[result["item"] == "Wheat", "production"].iloc[0])

    rice_average = float(result.loc[result["item"] == "Rice", "production"].iloc[0])

    check_close(wheat_average, 30.0, "Wheat production average")

    check_close(rice_average, 30.0, "Rice production average")

    print("PASS: get_average_table")


def test_yearly_total(sample_data: pd.DataFrame) -> None:
    """Test yearly production totals."""

    result = get_yearly_total(
        dataframe=sample_data, value_column="production", year_column="year"
    )

    total_2020 = float(result.loc[result["year"] == 2020, "production"].iloc[0])

    total_2021 = float(result.loc[result["year"] == 2021, "production"].iloc[0])

    check_close(total_2020, 30.0, "2020 production total")

    check_close(total_2021, 120.0, "2021 production total")

    print("PASS: get_yearly_total")


def test_yearly_average(sample_data: pd.DataFrame) -> None:
    """Test yearly production averages."""

    result = get_yearly_average(
        dataframe=sample_data, value_column="production", year_column="year"
    )

    average_2020 = float(result.loc[result["year"] == 2020, "production"].iloc[0])

    average_2021 = float(result.loc[result["year"] == 2021, "production"].iloc[0])

    check_close(average_2020, 15.0, "2020 production average")

    check_close(average_2021, 40.0, "2021 production average")

    print("PASS: get_yearly_average")


def test_correlation_table(sample_data: pd.DataFrame) -> None:
    """Test correlation table creation."""

    result = get_correlation_table(
        dataframe=sample_data,
        selected_columns=["area_harvested", "yield", "production"],
    )

    assert not result.empty

    assert "column_name" in result.columns
    assert "production" in result.columns

    print("PASS: get_correlation_table")


def test_outlier_rows() -> None:
    """Test outlier detection with a clear unusual value."""

    outlier_data = pd.DataFrame({"production": [10.0, 11.0, 12.0, 13.0, 14.0, 1000.0]})

    result = get_outlier_rows(
        dataframe=outlier_data, column_name="production", iqr_multiplier=1.5
    )

    assert len(result) == 1

    detected_value = float(result["production"].iloc[0])

    check_close(detected_value, 1000.0, "Detected outlier")

    print("PASS: get_outlier_rows")


def test_growth_table(sample_data: pd.DataFrame) -> None:
    """Test production growth between two years."""

    result = get_growth_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        year_column="year",
        first_year=2020,
        last_year=2021,
        top_n=10,
        ascending=False,
    )

    wheat_row = result[result["item"] == "Wheat"]

    rice_row = result[result["item"] == "Rice"]

    wheat_growth = float(wheat_row["growth_value"].iloc[0])

    rice_growth = float(rice_row["growth_value"].iloc[0])

    # Wheat: 2020 = 10, 2021 = 30 + 50 = 80.
    check_close(wheat_growth, 70.0, "Wheat production growth")

    # Rice: 2020 = 20, 2021 = 40.
    check_close(rice_growth, 20.0, "Rice production growth")

    print("PASS: get_growth_table")


def test_expected_vs_observed(sample_data: pd.DataFrame) -> None:
    """Test expected and observed production values."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        keep_columns=["area", "item", "year", "production"],
        aggregation="mean",
    )

    assert "expected_production" in result.columns

    assert "production_difference" in result.columns

    wheat_rows = result[result["item"] == "Wheat"]

    expected_wheat = float(wheat_rows["expected_production"].iloc[0])

    check_close(expected_wheat, 30.0, "Expected Wheat production")

    print("PASS: get_expected_vs_observed")


def test_relationship_summary(sample_data: pd.DataFrame) -> None:
    """Test selected numeric-column summaries."""

    result = get_relationship_summary(
        dataframe=sample_data,
        selected_columns=[
            "area_harvested",
            "yield",
            "production",
            "productivity_ratio",
        ],
    )

    assert not result.empty

    assert "production" in result.columns
    assert "yield" in result.columns

    print("PASS: get_relationship_summary")


def test_show_and_save(sample_data: pd.DataFrame) -> None:
    """Test displaying and saving a result table."""

    with TemporaryDirectory() as temporary_folder:
        folder_path = Path(temporary_folder)

        output_path = show_and_save(
            data=sample_data,
            title="Dry Run Sample Data",
            file_name="dry_run_sample.csv",
            output_folder=folder_path,
            rows_to_show=2,
            keep_index=False,
        )

        assert output_path.exists()

    print("PASS: show_and_save")


# Use several crops and years with varied measurements to exercise the EDA helpers.
def create_varied_data() -> pd.DataFrame:
    data = pd.DataFrame(
        {
            "area": ["India", "India", "India", "India"],
            "item": ["Wheat", "Rice", "Wheat", "Rice"],
            "year": [2020, 2020, 2021, 2021],
            "area_harvested": [10.0, 30.0, 20.0, 40.0],
            "yield": [1000.0, 0.0, 1500.0, 1000.0],
            "production": [10.0, 0.0, 40.0, 40.0],
            "productivity_ratio": [1.0, 0.0, 2.0, 1.0],
        }
    )
    return data


# Check valid and invalid analytical inputs using controlled samples.
def test_validation(data: pd.DataFrame) -> None:
    validate_dataset(data)
    invalid = [
        data.drop(columns=["yield"]),
        pd.concat([data, data]),
        data.assign(production=float("inf")),
        data.assign(year=2020.5),
        data.assign(area_harvested=0),
        data.assign(productivity_ratio=99),
        data.assign(production=-1),
        data.assign(production=float("nan")),
    ]
    for bad_data in invalid:
        try:
            validate_dataset(bad_data)
        except ValueError:
            continue
        raise AssertionError("Invalid dataset accepted")
    print("PASS: dataset validation")


# Compare the grouped weighted yield with its known expected value.
def test_weighted(
    data: pd.DataFrame, group: str, key: str | int, expected: float
) -> None:
    result = get_weighted_yield(data, group).set_index(group)
    check_close(
        float(result["calculated_yield_kg_ha"].astype(float).loc[key]), expected, group
    )
    print(f"PASS: weighted yield by {group}")


# Use a controlled discrepancy to verify the yield review calculation.
def test_yield_review(data: pd.DataFrame) -> None:
    result = get_yield_review(data)
    assert len(result) == 1
    assert result.iloc[0]["item"] == "Wheat"
    assert result.iloc[0]["year"] == 2021
    check_close(float(result.iloc[0]["calculated_yield"]), 2000, "Calculated yield")
    check_close(float(result.iloc[0]["relative_difference_pct"]), 100 / 3, "Difference")
    print("PASS: yield discrepancy")


# Compare the percentage change with the manually expected result.
def test_percentage(data: pd.DataFrame, group: str, key: str, expected: float) -> None:
    result = get_percentage_growth(data, group).set_index(group)
    check_close(float(result["growth_pct"].astype(float).loc[key]), expected, group)
    print(f"PASS: percentage growth by {group}")


# A zero baseline must not produce a finite percentage growth value.
def test_zero_baseline(data: pd.DataFrame) -> None:
    # Percentage growth has no finite value if the comparison starts at zero.
    result = get_percentage_growth(data, "item").set_index("item")
    assert bool(result.loc[["Rice"], "growth_pct"].isna().all())
    print("PASS: zero baseline")


# Check that unusual values are flagged within their own crop group.
def test_group_outlier(column: str) -> None:
    data = pd.DataFrame(
        {
            "item": ["Rice"] * 6 + ["Wheat"] * 3,
            column: [10, 11, 12, 13, 14, 1000, 1, 2, 9999],
        }
    )
    result = get_crop_outliers(data, column)
    assert result[column].tolist() == [1000]
    print(f"PASS: crop outliers {column}")


# Run the EDA pipeline and verify the generated outputs.
def test_pipeline(data: pd.DataFrame) -> None:
    # First verify the generated reports; the deliberately corrupted report then tests
    # whether verification catches wrong values.
    with TemporaryDirectory() as temporary_folder:
        folder = Path(temporary_folder)
        run_eda(data, folder)
        run_additional_eda(data, folder)
        assert len(list(folder.glob("eda_*.csv"))) == 29
        zero = load_data(folder / "eda_zero_production.csv")
        assert len(zero) == 1 and zero.iloc[0]["item"] == "Rice"
        assert zero.iloc[0]["production"] == 0
        print("PASS: zero production report")
        print("PASS: 29 report files")
        audit = pd.DataFrame(
            {
                "check": [
                    "final_rows",
                    "yield_discrepancies_flagged",
                    "zero_production_records_retained",
                ],
                "count": [4, 1, 1],
            }
        )
        save_data(audit, "cleaning_audit.csv", folder / "cleaning_audit")
        verify_eda_outputs(data, folder)
        print("PASS: automated output verification")
        # Deliberately corrupt a report to ensure verification detects failure.
        path = folder / "eda_weighted_yield_by_year.csv"
        wrong = load_data(path)
        wrong["calculated_yield_kg_ha"] = -1
        wrong.to_csv(path, index=False)
        try:
            verify_eda_outputs(data, folder)
        except RuntimeError:
            print("PASS: corrupted report rejected (expected failure above)")
        else:
            raise AssertionError("Corrupted report accepted")


# Execute the controlled checks and report their results in the terminal.
def run_dry_run() -> None:
    """Run all controlled EDA dry-run checks."""

    # Basic calculations use the simple sample, while the later varied sample
    # exercises weighted statistics and edge cases.
    print("\nEDA DRY RUN")
    print("===========\n")

    sample_data = create_sample_data()

    test_load_and_save(sample_data)
    test_dataset_info(sample_data)
    test_column_types(sample_data)
    test_missing_values(sample_data)
    test_summary_statistics(sample_data)
    test_min_max_mean(sample_data)
    test_count_table(sample_data)
    test_total_table(sample_data)
    test_average_table(sample_data)
    test_yearly_total(sample_data)
    test_yearly_average(sample_data)
    test_correlation_table(sample_data)
    test_outlier_rows()
    test_growth_table(sample_data)
    test_expected_vs_observed(sample_data)
    test_relationship_summary(sample_data)
    test_show_and_save(sample_data)

    varied = create_varied_data()
    test_validation(varied)
    test_weighted(varied, "year", 2020, 250.0)
    test_weighted(varied, "item", "Wheat", 5000 / 3)
    test_weighted(varied, "area", "India", 900.0)
    test_yield_review(varied)
    test_percentage(varied, "item", "Wheat", 300.0)
    test_percentage(varied, "area", "India", 700.0)
    test_zero_baseline(varied)
    for column in ["production", "yield", "area_harvested"]:
        test_group_outlier(column)
    test_pipeline(varied)
    print("32 dry-run check groups passed")
    print("\n================================")
    print("ALL EDA DRY-RUN TESTS PASSED")
    print("================================")


# Start the controlled dry run when this script is executed directly.
def main() -> None:
    run_dry_run()


if __name__ == "__main__":
    main()
