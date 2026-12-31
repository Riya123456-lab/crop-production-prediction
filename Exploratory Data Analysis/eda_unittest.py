"""
eda_unittest.py

Unit tests and edge-case tests for exploratory_data_analysis.py.
"""

from pathlib import Path

import pandas as pd
import pytest

from exploratory_data_analysis import (
    validate_dataset,
    get_weighted_yield,
    get_yield_review,
    get_percentage_growth,
    get_crop_outliers,
    run_eda,
    run_additional_eda,
    verify_eda_outputs,
    reports_match,
    EXPECTED_REPORTS,
    get_average_table,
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


# Provide a small, predictable crop dataset for the tests.
@pytest.fixture
def sample_data() -> pd.DataFrame:
    """Create a small crop dataset with known values."""

    return pd.DataFrame(
        {
            "area": ["India", "India", "Malaysia", "Malaysia", "India"],
            "item": ["Wheat", "Rice", "Wheat", "Rice", "Wheat"],
            "year": [2020, 2020, 2021, 2021, 2021],
            "area_harvested": [10.0, 20.0, 30.0, 40.0, 50.0],
            "yield": [1000.0, 1100.0, 1200.0, 1300.0, 1400.0],
            "production": [10.0, 20.0, 30.0, 40.0, 50.0],
            "productivity_ratio": [1.0, 1.0, 1.0, 1.0, 1.0],
        }
    )


# Keep the expected schema while supplying an empty DataFrame.
@pytest.fixture
def empty_data() -> pd.DataFrame:
    """Create an empty dataframe with crop columns."""

    return pd.DataFrame(
        columns=[
            "area",
            "item",
            "year",
            "area_harvested",
            "yield",
            "production",
            "productivity_ratio",
        ]
    )


def test_load_data(sample_data: pd.DataFrame, tmp_path: Path) -> None:
    """Test loading a valid CSV file."""

    # Round-trip the fixture through a temporary CSV rather than relying on a file
    # left over from a previous test.
    file_path = tmp_path / "sample.csv"

    sample_data.to_csv(file_path, index=False)

    loaded_data = load_data(file_path)

    pd.testing.assert_frame_equal(loaded_data, sample_data)


def test_load_data_missing_file(tmp_path: Path) -> None:
    """Test loading a CSV file that does not exist."""

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_data(missing_file)


def test_save_data(sample_data: pd.DataFrame, tmp_path: Path) -> None:
    """Test saving a dataframe."""

    output_path = save_data(
        data=sample_data,
        file_name="saved.csv",
        output_folder=tmp_path,
        keep_index=False,
    )

    assert output_path.exists()

    saved_data = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(saved_data, sample_data)


def test_save_data_creates_folder(sample_data: pd.DataFrame, tmp_path: Path) -> None:
    """Test automatic output-folder creation."""

    output_folder = tmp_path / "new_folder"

    output_path = save_data(
        data=sample_data, file_name="saved.csv", output_folder=output_folder
    )

    assert output_folder.exists()
    assert output_path.exists()


def test_save_data_with_index(sample_data: pd.DataFrame, tmp_path: Path) -> None:
    """Test saving a dataframe with its index."""

    output_path = save_data(
        data=sample_data,
        file_name="with_index.csv",
        output_folder=tmp_path,
        keep_index=True,
    )

    saved_data = pd.read_csv(output_path)

    assert "Unnamed: 0" in saved_data.columns


def test_get_dataset_info(sample_data: pd.DataFrame) -> None:
    """Test dataset information."""

    result = get_dataset_info(
        dataframe=sample_data,
        area_column="area",
        item_column="item",
        year_column="year",
    )

    values = dict(zip(result["detail"], result["value"]))

    assert values["total_rows"] == 5
    assert values["total_columns"] == 7
    assert values["total_areas"] == 2
    assert values["total_items"] == 2
    assert values["start_year"] == 2020
    assert values["end_year"] == 2021


def test_get_dataset_info_missing_column(sample_data: pd.DataFrame) -> None:
    """Test dataset information with a missing column."""

    with pytest.raises(KeyError):
        get_dataset_info(
            dataframe=sample_data,
            area_column="wrong_area",
            item_column="item",
            year_column="year",
        )


def test_get_column_types(sample_data: pd.DataFrame) -> None:
    """Test dataframe datatype information."""

    result = get_column_types(sample_data)

    assert list(result.columns) == ["column_name", "data_type"]

    assert len(result) == len(sample_data.columns)


def test_get_column_types_empty(empty_data: pd.DataFrame) -> None:
    """Test datatype information for empty data."""

    result = get_column_types(empty_data)

    assert len(result) == len(empty_data.columns)


def test_get_missing_values(sample_data: pd.DataFrame) -> None:
    """Test missing-value calculations."""

    data = sample_data.copy()

    data.loc[0, "production"] = None

    result = get_missing_values(data)

    production_row = result[result["column_name"] == "production"]

    assert production_row["missing_values"].iloc[0] == 1


def test_get_missing_values_no_missing(sample_data: pd.DataFrame) -> None:
    """Test a dataframe without missing values."""

    result = get_missing_values(sample_data)

    assert result["missing_values"].sum() == 0


def test_get_summary_statistics(sample_data: pd.DataFrame) -> None:
    """Test summary statistics."""

    result = get_summary_statistics(sample_data)

    assert "production" in result.columns
    assert "yield" in result.columns
    assert not result.empty


def test_get_min_max_mean(sample_data: pd.DataFrame) -> None:
    """Test minimum, maximum, and mean values."""

    result = get_min_max_mean(sample_data)

    production_row = result[result["column_name"] == "production"]

    assert production_row["minimum"].iloc[0] == pytest.approx(10.0)

    assert production_row["maximum"].iloc[0] == pytest.approx(50.0)

    assert production_row["mean"].iloc[0] == pytest.approx(30.0)


def test_get_count_table(sample_data: pd.DataFrame) -> None:
    """Test grouped value counts."""

    result = get_count_table(dataframe=sample_data, column_name="item", top_n=10)

    wheat_count = result.loc[result["item"] == "Wheat", "record_count"].iloc[0]

    rice_count = result.loc[result["item"] == "Rice", "record_count"].iloc[0]

    assert wheat_count == 3
    assert rice_count == 2


def test_get_count_table_top_n(sample_data: pd.DataFrame) -> None:
    """Test the top_n limit for value counts."""

    result = get_count_table(dataframe=sample_data, column_name="item", top_n=1)

    assert len(result) == 1


def test_get_count_table_missing_column(sample_data: pd.DataFrame) -> None:
    """Test counting a missing column."""

    with pytest.raises(KeyError):
        get_count_table(dataframe=sample_data, column_name="missing_column")


def test_get_total_table(sample_data: pd.DataFrame) -> None:
    """Test grouped totals."""

    result = get_total_table(
        dataframe=sample_data, group_column="item", value_column="production", top_n=10
    )

    wheat_total = result.loc[result["item"] == "Wheat", "production"].iloc[0]

    rice_total = result.loc[result["item"] == "Rice", "production"].iloc[0]

    assert wheat_total == pytest.approx(90.0)

    assert rice_total == pytest.approx(60.0)


def test_get_total_table_descending(sample_data: pd.DataFrame) -> None:
    """Test descending grouped-total sorting."""

    result = get_total_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        ascending=False,
    )

    assert result.iloc[0]["item"] == "Wheat"


def test_get_total_table_ascending(sample_data: pd.DataFrame) -> None:
    """Test ascending grouped-total sorting."""

    result = get_total_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        ascending=True,
    )

    assert result.iloc[0]["item"] == "Rice"


def test_get_total_table_top_n(sample_data: pd.DataFrame) -> None:
    """Test top_n for grouped totals."""

    # Check that limiting a ranking also limits the number of rows returned.
    result = get_total_table(
        dataframe=sample_data, group_column="item", value_column="production", top_n=1
    )

    assert len(result) == 1


def test_get_total_table_missing_column(sample_data: pd.DataFrame) -> None:
    """Test grouped totals with a missing column."""

    with pytest.raises(KeyError):
        get_total_table(
            dataframe=sample_data, group_column="item", value_column="wrong_column"
        )


def test_get_average_table(sample_data: pd.DataFrame) -> None:
    """Test grouped averages."""

    result = get_average_table(
        dataframe=sample_data, group_column="item", value_column="production"
    )

    wheat_average = result.loc[result["item"] == "Wheat", "production"].iloc[0]

    rice_average = result.loc[result["item"] == "Rice", "production"].iloc[0]

    assert wheat_average == pytest.approx(30.0)

    assert rice_average == pytest.approx(30.0)


def test_get_average_table_top_n(sample_data: pd.DataFrame) -> None:
    """Test top_n for grouped averages."""

    result = get_average_table(
        dataframe=sample_data, group_column="item", value_column="production", top_n=1
    )

    assert len(result) == 1


def test_get_yearly_total(sample_data: pd.DataFrame) -> None:
    """Test yearly totals."""

    result = get_yearly_total(
        dataframe=sample_data, value_column="production", year_column="year"
    )

    value_2020 = result.loc[result["year"] == 2020, "production"].iloc[0]

    value_2021 = result.loc[result["year"] == 2021, "production"].iloc[0]

    assert value_2020 == pytest.approx(30.0)

    assert value_2021 == pytest.approx(120.0)


def test_get_yearly_average(sample_data: pd.DataFrame) -> None:
    """Test yearly averages."""

    result = get_yearly_average(
        dataframe=sample_data, value_column="production", year_column="year"
    )

    value_2020 = result.loc[result["year"] == 2020, "production"].iloc[0]

    value_2021 = result.loc[result["year"] == 2021, "production"].iloc[0]

    assert value_2020 == pytest.approx(15.0)

    assert value_2021 == pytest.approx(40.0)


def test_get_yearly_total_missing_column(sample_data: pd.DataFrame) -> None:
    """Test yearly totals with a missing column."""

    with pytest.raises(KeyError):
        get_yearly_total(dataframe=sample_data, value_column="wrong_column")


def test_get_correlation_table_selected(sample_data: pd.DataFrame) -> None:
    """Test correlation using selected columns."""

    result = get_correlation_table(
        dataframe=sample_data,
        selected_columns=["area_harvested", "yield", "production"],
    )

    assert "column_name" in result.columns
    assert "production" in result.columns
    assert len(result) == 3


def test_get_correlation_table_all_numeric(sample_data: pd.DataFrame) -> None:
    """Test correlation using all numeric columns."""

    result = get_correlation_table(dataframe=sample_data)

    assert not result.empty
    assert "column_name" in result.columns


def test_get_correlation_table_some_missing(sample_data: pd.DataFrame) -> None:
    """Test correlation when some requested columns are missing."""

    result = get_correlation_table(
        dataframe=sample_data, selected_columns=["production", "missing_column"]
    )

    assert "production" in result.columns


def test_get_correlation_table_no_columns(sample_data: pd.DataFrame) -> None:
    """Test correlation when no selected columns exist."""

    with pytest.raises(ValueError, match="None of the selected columns were found"):
        get_correlation_table(
            dataframe=sample_data, selected_columns=["wrong_one", "wrong_two"]
        )


def test_get_outlier_rows() -> None:
    """Test detection of a clear outlier."""

    data = pd.DataFrame({"production": [10.0, 11.0, 12.0, 13.0, 14.0, 1000.0]})

    result = get_outlier_rows(dataframe=data, column_name="production")

    assert len(result) == 1

    assert result["production"].iloc[0] == pytest.approx(1000.0)


def test_get_outlier_rows_no_outlier() -> None:
    """Test data without an unusual value."""

    data = pd.DataFrame({"production": [10.0, 11.0, 12.0, 13.0, 14.0]})

    result = get_outlier_rows(dataframe=data, column_name="production")

    assert result.empty


def test_get_outlier_rows_missing_column(sample_data: pd.DataFrame) -> None:
    """Test outlier detection with a missing column."""

    with pytest.raises(KeyError):
        get_outlier_rows(dataframe=sample_data, column_name="wrong_column")


def test_get_growth_table(sample_data: pd.DataFrame) -> None:
    """Test grouped growth calculations."""

    # Use known endpoint values so the expected change can be worked out by hand.
    result = get_growth_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        year_column="year",
        first_year=2020,
        last_year=2021,
    )

    wheat_growth = result.loc[result["item"] == "Wheat", "growth_value"].iloc[0]

    rice_growth = result.loc[result["item"] == "Rice", "growth_value"].iloc[0]

    assert wheat_growth == pytest.approx(70.0)

    assert rice_growth == pytest.approx(20.0)


def test_get_growth_table_automatic_years(sample_data: pd.DataFrame) -> None:
    """Test automatic year selection."""

    result = get_growth_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        year_column="year",
    )

    assert not result.empty

    assert "growth_value" in result.columns


def test_get_growth_table_top_n(sample_data: pd.DataFrame) -> None:
    """Test top_n for growth calculations."""

    result = get_growth_table(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        first_year=2020,
        last_year=2021,
        top_n=1,
    )

    assert len(result) == 1


def test_get_growth_table_missing_group() -> None:
    """Test growth when a group is absent in one year."""

    data = pd.DataFrame(
        {
            "item": ["Wheat", "Rice", "Wheat"],
            "year": [2020, 2020, 2021],
            "production": [10.0, 20.0, 30.0],
        }
    )

    result = get_growth_table(
        dataframe=data,
        group_column="item",
        value_column="production",
        first_year=2020,
        last_year=2021,
    )

    assert len(result) == 1

    assert result["item"].iloc[0] == "Wheat"


def test_get_expected_vs_observed_mean(sample_data: pd.DataFrame) -> None:
    """Test mean expected-versus-observed values."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        aggregation="mean",
    )

    assert "expected_production" in result.columns

    assert "production_difference" in result.columns

    wheat_expected = result.loc[result["item"] == "Wheat", "expected_production"].iloc[
        0
    ]

    assert wheat_expected == pytest.approx(30.0)


def test_get_expected_vs_observed_sum(sample_data: pd.DataFrame) -> None:
    """Test sum aggregation."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        aggregation="sum",
    )

    wheat_expected = result.loc[result["item"] == "Wheat", "expected_production"].iloc[
        0
    ]

    assert wheat_expected == pytest.approx(90.0)


def test_get_expected_vs_observed_min(sample_data: pd.DataFrame) -> None:
    """Test minimum aggregation."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        aggregation="min",
    )

    wheat_expected = result.loc[result["item"] == "Wheat", "expected_production"].iloc[
        0
    ]

    assert wheat_expected == pytest.approx(10.0)


def test_get_expected_vs_observed_max(sample_data: pd.DataFrame) -> None:
    """Test maximum aggregation."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        aggregation="max",
    )

    wheat_expected = result.loc[result["item"] == "Wheat", "expected_production"].iloc[
        0
    ]

    assert wheat_expected == pytest.approx(50.0)


def test_get_expected_vs_observed_median(sample_data: pd.DataFrame) -> None:
    """Test median aggregation."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        aggregation="median",
    )

    wheat_expected = result.loc[result["item"] == "Wheat", "expected_production"].iloc[
        0
    ]

    assert wheat_expected == pytest.approx(30.0)


def test_get_expected_vs_observed_keep_columns(sample_data: pd.DataFrame) -> None:
    """Test selected expected-versus-observed columns."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        keep_columns=["area", "item", "year", "production"],
        aggregation="mean",
    )

    assert list(result.columns) == [
        "area",
        "item",
        "year",
        "production",
        "expected_production",
        "production_difference",
    ]


def test_expected_vs_observed_missing_keep_column(sample_data: pd.DataFrame) -> None:
    """Test unavailable keep columns."""

    result = get_expected_vs_observed(
        dataframe=sample_data,
        group_column="item",
        value_column="production",
        keep_columns=["item", "missing_column"],
    )

    assert "missing_column" not in result.columns
    assert "item" in result.columns


def test_get_relationship_summary(sample_data: pd.DataFrame) -> None:
    """Test relationship summary statistics."""

    result = get_relationship_summary(
        dataframe=sample_data,
        selected_columns=["area_harvested", "yield", "production"],
    )

    assert not result.empty

    assert "production" in result.columns
    assert "yield" in result.columns


def test_relationship_summary_some_missing(sample_data: pd.DataFrame) -> None:
    """Test relationship summary with some missing columns."""

    result = get_relationship_summary(
        dataframe=sample_data, selected_columns=["production", "wrong_column"]
    )

    assert "production" in result.columns


def test_relationship_summary_no_columns(sample_data: pd.DataFrame) -> None:
    """Test relationship summary with no valid columns."""

    with pytest.raises(ValueError, match="None of the selected columns were found"):
        get_relationship_summary(
            dataframe=sample_data, selected_columns=["wrong_one", "wrong_two"]
        )


def test_relationship_summary_no_numeric(sample_data: pd.DataFrame) -> None:
    """Test relationship summary without numeric columns."""

    with pytest.raises(ValueError, match="No numeric columns were found"):
        get_relationship_summary(
            dataframe=sample_data, selected_columns=["area", "item"]
        )


def test_show_and_save(sample_data: pd.DataFrame, tmp_path: Path) -> None:
    """Test displaying and saving a table."""

    output_path = show_and_save(
        data=sample_data,
        title="Test Data",
        file_name="test_output.csv",
        output_folder=tmp_path,
        rows_to_show=2,
    )

    assert output_path.exists()


def test_show_and_save_saves_complete_data(
    sample_data: pd.DataFrame, tmp_path: Path
) -> None:
    """Test that rows_to_show does not limit saved data."""

    output_path = show_and_save(
        data=sample_data,
        title="Test Data",
        file_name="complete_output.csv",
        output_folder=tmp_path,
        rows_to_show=1,
    )

    saved_data = pd.read_csv(output_path)

    assert len(saved_data) == len(sample_data)


def test_total_table_with_missing_values(sample_data: pd.DataFrame) -> None:
    """Test grouped totals with missing numeric values."""

    data = sample_data.copy()

    data.loc[0, "production"] = None

    result = get_total_table(
        dataframe=data, group_column="item", value_column="production"
    )

    wheat_total = result.loc[result["item"] == "Wheat", "production"].iloc[0]

    assert wheat_total == pytest.approx(80.0)


def test_average_table_with_missing_values(sample_data: pd.DataFrame) -> None:
    """Test grouped averages with missing values."""

    data = sample_data.copy()

    data.loc[0, "production"] = None

    result = get_average_table(
        dataframe=data, group_column="item", value_column="production"
    )

    wheat_average = result.loc[result["item"] == "Wheat", "production"].iloc[0]

    assert wheat_average == pytest.approx(40.0)


def test_group_functions_do_not_modify_original(sample_data: pd.DataFrame) -> None:
    """Test that grouped calculations leave input data unchanged."""

    # A later analysis may reuse the same DataFrame, so comparing the input is as
    # important as checking the result.
    original_data = sample_data.copy(deep=True)

    get_total_table(
        dataframe=sample_data, group_column="item", value_column="production"
    )

    get_average_table(
        dataframe=sample_data, group_column="item", value_column="production"
    )

    pd.testing.assert_frame_equal(sample_data, original_data)


# Supply a fixture with multiple crops and years to test grouped calculations.
@pytest.fixture
def varied_data() -> pd.DataFrame:
    return pd.DataFrame(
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


# A correctly structured dataset should pass validation.
def test_validate_valid(varied_data: pd.DataFrame) -> None:
    validate_dataset(varied_data)


# Check that invalid schema or record structure fails validation.
@pytest.mark.parametrize("case", ["missing", "empty", "duplicate"])
def test_validate_structure(varied_data: pd.DataFrame, case: str) -> None:
    if case == "missing":
        data = varied_data.drop(columns=["yield"])
    elif case == "empty":
        data = varied_data.iloc[:0]
    else:
        data = pd.concat([varied_data, varied_data])
    with pytest.raises(ValueError):
        validate_dataset(data)


# Check that invalid numeric crop measurements are rejected.
@pytest.mark.parametrize(
    "column,value",
    [
        ("production", -1),
        ("production", float("inf")),
        ("production", float("nan")),
        ("production", "invalid"),
        ("area_harvested", 0),
        ("year", 2020.5),
        ("year", 0),
        ("year", 10000),
        ("yield", -1),
        ("productivity_ratio", 99),
    ],
)
def test_validate_numeric(
    varied_data: pd.DataFrame, column: str, value: float | str
) -> None:
    with pytest.raises(ValueError):
        validate_dataset(varied_data.assign(**{column: value}))


# Check weighted yield against a calculation based on total production and area.
@pytest.mark.parametrize(
    "group,key,expected",
    [
        ("year", 2020, 250.0),
        ("year", 2021, 80000 / 60),
        ("item", "Wheat", 50000 / 30),
        ("item", "Rice", 40000 / 70),
        ("area", "India", 900.0),
    ],
)
def test_weighted_yield(
    varied_data: pd.DataFrame, group: str, key: str | int, expected: float
) -> None:
    # Use the ratio of totals with the hectare-to-kilogram conversion rather than
    # averaging individual yield values.
    result = get_weighted_yield(varied_data, group).set_index(group)
    assert result.loc[key, "calculated_yield_kg_ha"] == pytest.approx(expected)
    assert result.loc[key, "weighted_productivity_t_ha"] == pytest.approx(
        expected / 1000
    )


# Check the difference between reported and calculated crop yield.
def test_yield_discrepancy(varied_data: pd.DataFrame) -> None:
    result = get_yield_review(varied_data)
    assert len(result) == 1
    assert result.iloc[0]["item"] == "Wheat"
    assert result.iloc[0]["year"] == 2021
    assert result.iloc[0]["calculated_yield"] == pytest.approx(2000)
    assert result.iloc[0]["relative_difference_pct"] == pytest.approx(100 / 3)


# Check the discrepancy flag at the stated threshold.
@pytest.mark.parametrize(
    "reported,ratio,flagged",
    [
        (1000.0, 1.05, False),
        (1000.0, 1.051, True),
        (1000.0, 0.95, False),
        (1000.0, 0.949, True),
        (0.0, 0.0, False),
        (0.0, 1.0, True),
    ],
)
def test_yield_threshold(reported: float, ratio: float, flagged: bool) -> None:
    data = pd.DataFrame({"yield": [reported], "productivity_ratio": [ratio]})
    assert (not get_yield_review(data).empty) == flagged


# Verify the endpoint percentage change against sample values.
@pytest.mark.parametrize(
    "group,key,expected", [("item", "Wheat", 300.0), ("area", "India", 700.0)]
)
def test_percentage_growth(
    varied_data: pd.DataFrame, group: str, key: str, expected: float
) -> None:
    result = get_percentage_growth(varied_data, group).set_index(group)
    assert result.loc[key, "growth_pct"] == pytest.approx(expected)


# Check boundary cases where a growth percentage is not meaningful.
@pytest.mark.parametrize(
    "first,last,expected", [(20.0, 10.0, -50.0), (20.0, 20.0, 0.0), (0.0, 10.0, None)]
)
def test_growth_edge_cases(first: float, last: float, expected: float | None) -> None:
    # Handle comparisons that lack a usable baseline without inventing a growth
    # percentage.
    data = pd.DataFrame(
        {"item": ["Rice", "Rice"], "year": [2020, 2021], "production": [first, last]}
    )
    value = get_percentage_growth(data, "item")["growth_pct"].iloc[0]
    if expected is None:
        assert pd.isna(value)
    else:
        assert value == pytest.approx(expected)


# Verify crop-specific IQR detection using known unusual observations.
@pytest.mark.parametrize("column", ["production", "yield", "area_harvested"])
def test_crop_outliers(column: str) -> None:
    data = pd.DataFrame(
        {
            "item": ["Rice"] * 6 + ["Wheat"] * 3,
            column: [10, 11, 12, 13, 14, 1000, 1, 2, 9999],
        }
    )
    assert get_crop_outliers(data, column)[column].tolist() == [1000]


# Check that very small groups are handled without misleading outlier flags.
def test_small_crop_group() -> None:
    # A small group should not be treated like a well-populated outlier distribution.
    data = pd.DataFrame({"item": ["Rice"] * 3, "production": [1, 2, 999]})
    assert get_crop_outliers(data, "production").empty


# Generate the EDA output files in a temporary directory for the report checks.
@pytest.fixture
def report_folder(varied_data: pd.DataFrame, tmp_path: Path) -> Path:
    run_eda(varied_data, tmp_path)
    run_additional_eda(varied_data, tmp_path)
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
    save_data(audit, "cleaning_audit.csv", tmp_path / "cleaning_audit")
    return tmp_path


# Verify that running the EDA creates the expected report files.
def test_pipeline_reports(report_folder: Path) -> None:
    # Verify the complete report set in an isolated folder, not an existing directory
    # containing old outputs.
    assert len(EXPECTED_REPORTS) == 29
    assert {p.name for p in report_folder.glob("eda_*.csv")} == set(EXPECTED_REPORTS)
    zero = load_data(report_folder / "eda_zero_production.csv")
    assert len(zero) == 1
    assert zero.iloc[0]["item"] == "Rice"
    assert zero.iloc[0]["year"] == 2020
    assert zero.iloc[0]["production"] == 0


# Check the independent validation of the generated reports.
def test_pipeline_verification(varied_data: pd.DataFrame, report_folder: Path) -> None:
    verify_eda_outputs(varied_data, report_folder)


# Make sure the reporting workflow rejects invalid input.
@pytest.mark.parametrize("case", ["missing", "incorrect", "audit"])
def test_pipeline_rejects_errors(
    varied_data: pd.DataFrame, report_folder: Path, case: str
) -> None:
    # Try a missing report, a wrong calculated value and an invalid audit count; all
    # should fail verification.
    path = report_folder / "eda_weighted_yield_by_year.csv"
    if case == "missing":
        path.unlink()
    elif case == "incorrect":
        data = load_data(path).assign(calculated_yield_kg_ha=-1)
        data.to_csv(path, index=False)
    else:
        path = report_folder / "cleaning_audit" / "cleaning_audit.csv"
        data = load_data(path).assign(count=999)
        data.to_csv(path, index=False)
    with pytest.raises(RuntimeError):
        verify_eda_outputs(varied_data, report_folder)


# Compare report values using the intended numeric tolerance.
def test_reports_match_values() -> None:
    data = pd.DataFrame({"value": [1.0, 2.0]})
    assert reports_match(data, data.copy())
    assert not reports_match(data, pd.DataFrame({"value": [1.0, 3.0]}))


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))


if __name__ == "__main__":
    main()
