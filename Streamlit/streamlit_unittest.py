"""Unit and edge-case tests for the Streamlit crop dashboard."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
import pandas as pd
import pytest

from streamlit_app import (
    COLUMNS,
    FEATURES,
    calculate_formula_production,
    calculate_weighted_yield,
    filter_crop_data,
    get_annual_growth,
    get_correlations,
    get_crop_production,
    get_crop_yield,
    get_dashboard_metrics,
    get_endpoint_growth,
    get_group_summary,
    get_outliers,
    get_yearly_production,
    get_yield_discrepancies,
    load_crop_data,
    load_mysql_data,
    load_prediction_model,
    predict_production,
    reset_filters,
    show_download,
    show_geographical_analysis,
    show_reports,
    validate_crop_data,
    verify_source_data,
)


# Provide representative crop records covering different areas, items and years.
@pytest.fixture
def sample_crop_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "area": ["India", "India", "Malaysia", "Malaysia", "India"],
            "item": ["Wheat", "Rice", "Wheat", "Rice", "Wheat"],
            "year": [2020, 2020, 2021, 2021, 2022],
            "area_harvested": [10.0, 20.0, 30.0, 40.0, 50.0],
            "yield": [100.0, 200.0, 300.0, 400.0, 500.0],
            "production": [1.0, 4.0, 9.0, 16.0, 25.0],
        }
    )


# Add the productivity ratio to the sample data for validation tests.
@pytest.fixture
def analytical_crop_data(sample_crop_data: pd.DataFrame) -> pd.DataFrame:
    data = sample_crop_data.copy()

    data["productivity_ratio"] = data["production"] / data["area_harvested"]

    return data


# Use a mock fitted model with the expected feature names instead of training a model.
@pytest.fixture
def mock_model() -> MagicMock:
    model = MagicMock()
    model.feature_names_in_ = np.array(FEATURES)
    model.predict.return_value = np.array([3500.0])

    return model


# Load a temporary CSV and compare the records with the sample data.
def test_load_crop_data_reads_csv(
    tmp_path: Path, sample_crop_data: pd.DataFrame
) -> None:
    path = tmp_path / "crop_data.csv"
    sample_crop_data.to_csv(path, index=False)

    result = load_crop_data(path)

    pd.testing.assert_frame_equal(result, sample_crop_data)


# Check the dashboard loader's error for a missing CSV.
def test_load_crop_data_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_crop_data(tmp_path / "missing.csv")


# Check that an empty CSV cannot be loaded as valid crop data.
def test_load_crop_data_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(pd.errors.EmptyDataError):
        load_crop_data(path)


# Leave both category filters empty and check the selected year range.
def test_filter_crop_data_without_area_or_crop_filters(
    sample_crop_data: pd.DataFrame,
) -> None:
    result = filter_crop_data(sample_crop_data, [], [], 2020, 2021)

    assert len(result) == 4
    assert result["year"].min() == 2020
    assert result["year"].max() == 2021


# Check that the area filter returns only the selected location.
def test_filter_crop_data_by_area(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(sample_crop_data, ["Malaysia"], [], 2020, 2022)

    assert len(result) == 2
    assert set(result["area"]) == {"Malaysia"}


# Check that the crop filter returns only the chosen crop.
def test_filter_crop_data_by_crop(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(sample_crop_data, [], ["Rice"], 2020, 2022)

    assert len(result) == 2
    assert set(result["item"]) == {"Rice"}


# Apply area, crop and year conditions together.
def test_filter_crop_data_combined_filters(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(sample_crop_data, ["India"], ["Wheat"], 2022, 2022)

    assert len(result) == 1
    assert result.iloc[0]["production"] == 25.0


# Check that a valid selection with no matching records returns an empty result.
def test_filter_crop_data_no_matches(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(sample_crop_data, ["Malaysia"], ["Wheat"], 2022, 2022)

    assert result.empty


# Confirm filtering leaves the original DataFrame intact.
def test_filter_crop_data_does_not_modify_original(
    sample_crop_data: pd.DataFrame,
) -> None:
    # Changing a sidebar selection should not destroy source rows for a subsequent
    # selection.
    original = sample_crop_data.copy(deep=True)

    filter_crop_data(sample_crop_data, ["India"], ["Wheat"], 2020, 2022)

    pd.testing.assert_frame_equal(sample_crop_data, original)


# Check that multiple selected areas and crops are handled together.
def test_filter_multiple_selections(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(
        sample_crop_data, ["India", "Malaysia"], ["Wheat", "Rice"], 2020, 2022
    )

    assert len(result) == 5


# Check how the function handles a reversed year range.
def test_filter_reversed_years(sample_crop_data: pd.DataFrame) -> None:
    result = filter_crop_data(sample_crop_data, [], [], 2022, 2020)

    assert result.empty


# Compare the dashboard's summary values with the sample totals.
def test_get_dashboard_metrics(sample_crop_data: pd.DataFrame) -> None:
    result = get_dashboard_metrics(sample_crop_data)

    assert result["records"] == 5
    assert result["production"] == pytest.approx(55.0)
    assert result["yield"] == pytest.approx(300.0)
    assert result["area_harvested"] == pytest.approx(150.0)


# Check the production total separately for each year.
def test_get_yearly_production(sample_crop_data: pd.DataFrame) -> None:
    result = get_yearly_production(sample_crop_data)

    assert result["year"].tolist() == [2020, 2021, 2022]
    assert result["production"].tolist() == pytest.approx([5.0, 25.0, 25.0])


# Make sure the yearly summary works with one record.
def test_get_yearly_production_single_row() -> None:
    data = pd.DataFrame({"year": [2023], "production": [50.0]})

    result = get_yearly_production(data)

    assert len(result) == 1
    assert result.iloc[0]["year"] == 2023
    assert result.iloc[0]["production"] == pytest.approx(50.0)


# Check that crops are ranked by summed production.
def test_get_crop_production(sample_crop_data: pd.DataFrame) -> None:
    result = get_crop_production(sample_crop_data)

    assert result["item"].tolist() == ["Wheat", "Rice"]
    assert result["production"].tolist() == pytest.approx([35.0, 20.0])


# Check the requested limit on crop production rankings.
def test_get_crop_production_top_n(sample_crop_data: pd.DataFrame) -> None:
    result = get_crop_production(sample_crop_data, top_n=1)

    assert len(result) == 1
    assert result.iloc[0]["item"] == "Wheat"


# Check crop ranking by average reported yield.
def test_get_crop_yield(sample_crop_data: pd.DataFrame) -> None:
    result = get_crop_yield(sample_crop_data)

    assert set(result["item"]) == {"Wheat", "Rice"}
    assert result["yield"].tolist() == pytest.approx([300.0, 300.0])


# Check the requested limit on the yield ranking.
def test_get_crop_yield_top_n(sample_crop_data: pd.DataFrame) -> None:
    result = get_crop_yield(sample_crop_data, top_n=1)

    assert len(result) == 1


# Confirm that a valid analytical dataset passes the dashboard checks.
def test_validate_crop_data_valid(analytical_crop_data: pd.DataFrame) -> None:
    validate_crop_data(analytical_crop_data)


# Check that a dataset without records is rejected.
def test_validate_crop_data_empty(analytical_crop_data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_crop_data(analytical_crop_data.iloc[:0])


# Check that a missing required field causes validation to fail.
@pytest.mark.parametrize("column", COLUMNS)
def test_validate_crop_data_missing_column(
    analytical_crop_data: pd.DataFrame, column: str
) -> None:
    data = analytical_crop_data.drop(columns=[column])

    with pytest.raises(ValueError, match="Required columns"):
        validate_crop_data(data)


# Check that required measurements cannot contain missing values.
@pytest.mark.parametrize(
    "column", ["production", "yield", "area_harvested", "productivity_ratio"]
)
def test_validate_crop_data_missing_value(
    analytical_crop_data: pd.DataFrame, column: str
) -> None:
    analytical_crop_data.loc[0, column] = np.nan

    with pytest.raises(ValueError, match="Missing values"):
        validate_crop_data(analytical_crop_data)


# Check that identical duplicate records are rejected.
def test_validate_crop_data_duplicates(analytical_crop_data: pd.DataFrame) -> None:
    data = pd.concat(
        [analytical_crop_data, analytical_crop_data.iloc[[0]]], ignore_index=True
    )

    with pytest.raises(ValueError, match="Duplicate records"):
        validate_crop_data(data)


# Check that repeated area, crop and year combinations are rejected.
def test_validate_crop_data_duplicate_keys(analytical_crop_data: pd.DataFrame) -> None:
    duplicate = analytical_crop_data.iloc[[0]].copy()
    duplicate["production"] = 100.0

    data = pd.concat([analytical_crop_data, duplicate], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate records"):
        validate_crop_data(data)


# Check that blank geographical or crop labels cannot pass validation.
@pytest.mark.parametrize("column", ["area", "item"])
@pytest.mark.parametrize("value", ["", " "])
def test_validate_crop_data_blank_text(
    analytical_crop_data: pd.DataFrame, column: str, value: str
) -> None:
    analytical_crop_data.loc[0, column] = value

    with pytest.raises(ValueError, match="Blank area or crop"):
        validate_crop_data(analytical_crop_data)


# Check that infinite numeric values are not accepted.
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_validate_crop_data_infinite_values(
    analytical_crop_data: pd.DataFrame, value: float
) -> None:
    analytical_crop_data.loc[0, "production"] = value

    with pytest.raises(ValueError, match="Invalid numeric"):
        validate_crop_data(analytical_crop_data)


# Reject invalid harvested areas before calculating productivity.
@pytest.mark.parametrize("value", [0.0, -10.0])
def test_validate_crop_data_invalid_area(
    analytical_crop_data: pd.DataFrame, value: float
) -> None:
    analytical_crop_data.loc[0, "area_harvested"] = value

    with pytest.raises(ValueError, match="Harvested area"):
        validate_crop_data(analytical_crop_data)


# Check that negative production or yield values are rejected.
@pytest.mark.parametrize("column", ["production", "yield"])
def test_validate_crop_data_negative_measurement(
    analytical_crop_data: pd.DataFrame, column: str
) -> None:
    analytical_crop_data.loc[0, column] = -1.0

    with pytest.raises(ValueError, match="Negative measurements"):
        validate_crop_data(analytical_crop_data)


# Confirm zero production is accepted when the remaining fields are valid.
def test_validate_crop_data_zero_production(analytical_crop_data: pd.DataFrame) -> None:
    # Zero production and yield can be valid observations if harvested area is
    # positive.
    analytical_crop_data.loc[0, "production"] = 0.0
    analytical_crop_data.loc[0, "yield"] = 0.0
    analytical_crop_data.loc[0, "productivity_ratio"] = 0.0

    validate_crop_data(analytical_crop_data)


# Check that a fractional year fails validation.
def test_validate_crop_data_fractional_year(analytical_crop_data: pd.DataFrame) -> None:
    analytical_crop_data["year"] = analytical_crop_data["year"].astype(float)

    analytical_crop_data.loc[0, "year"] = 2020.5

    with pytest.raises(ValueError, match="Invalid year"):
        validate_crop_data(analytical_crop_data)


# Check that overlapping China aggregate records cannot pass validation.
def test_validate_crop_data_china_aggregate(analytical_crop_data: pd.DataFrame) -> None:
    analytical_crop_data.loc[0, "area"] = "China"

    with pytest.raises(ValueError, match="Overlapping China"):
        validate_crop_data(analytical_crop_data)


# Check that an inconsistent stored productivity ratio is rejected.
def test_validate_crop_data_incorrect_ratio(analytical_crop_data: pd.DataFrame) -> None:
    analytical_crop_data.loc[0, "productivity_ratio"] = 999.0

    with pytest.raises(AssertionError):
        validate_crop_data(analytical_crop_data)


# Ensure dashboard validation does not change the original data.
def test_validate_crop_data_preserves_original(
    analytical_crop_data: pd.DataFrame,
) -> None:
    original = analytical_crop_data.copy(deep=True)

    validate_crop_data(analytical_crop_data)

    pd.testing.assert_frame_equal(analytical_crop_data, original)


# Compare weighted yield with the total-based manual calculation.
def test_calculate_weighted_yield(sample_crop_data: pd.DataFrame) -> None:
    result = calculate_weighted_yield(sample_crop_data)

    assert result == pytest.approx(55000 / 150)


# Check the weighted-yield result when total harvested area is zero.
def test_weighted_yield_zero_area(sample_crop_data: pd.DataFrame) -> None:
    sample_crop_data["area_harvested"] = 0.0

    assert calculate_weighted_yield(sample_crop_data) == 0.0


# Check that zero production gives zero weighted yield.
def test_weighted_yield_zero_production(sample_crop_data: pd.DataFrame) -> None:
    sample_crop_data["production"] = 0.0

    assert calculate_weighted_yield(sample_crop_data) == 0.0


# Check the weighted-yield result for an empty selection.
def test_weighted_yield_empty_data(sample_crop_data: pd.DataFrame) -> None:
    assert calculate_weighted_yield(sample_crop_data.iloc[:0]) == 0.0


# Verify grouped totals, weighted yields and the expected number of rows.
@pytest.mark.parametrize(
    "group, expected_count", [("item", 2), ("area", 2), ("year", 3)]
)
def test_get_group_summary(
    sample_crop_data: pd.DataFrame, group: str, expected_count: int
) -> None:
    result = get_group_summary(sample_crop_data, group)

    assert len(result) == expected_count
    assert result["production"].sum() == pytest.approx(55.0)
    assert result["area_harvested"].sum() == pytest.approx(150.0)
    assert result["production"].is_monotonic_decreasing

    expected = result["production"] * 1000 / result["area_harvested"]

    np.testing.assert_allclose(result["weighted_yield"], expected)


# Check that crop yield is weighted by harvested area for each group.
def test_grouped_crop_weighted_yield(sample_crop_data: pd.DataFrame) -> None:
    result = get_group_summary(sample_crop_data, "item").set_index("item")

    assert result.loc["Wheat", "weighted_yield"] == pytest.approx(35000 / 90)

    assert result.loc["Rice", "weighted_yield"] == pytest.approx(20000 / 60)


# Verify growth percentages using consecutive annual production totals.
def test_get_annual_growth(sample_crop_data: pd.DataFrame) -> None:
    result = get_annual_growth(sample_crop_data)

    assert pd.isna(result.iloc[0]["growth"])
    assert result.iloc[1]["growth"] == pytest.approx(400.0)
    assert result.iloc[2]["growth"] == pytest.approx(0.0)


# Do not treat a gap in the years as a one-year comparison.
def test_annual_growth_missing_year(sample_crop_data: pd.DataFrame) -> None:
    data = sample_crop_data[sample_crop_data["year"] != 2021]

    result = get_annual_growth(data)

    assert result["growth"].isna().all()


# Check that the zero-baseline growth percentage stays undefined.
def test_annual_growth_zero_baseline(sample_crop_data: pd.DataFrame) -> None:
    # A zero prior-year total must not become an infinite growth percentage.
    sample_crop_data.loc[sample_crop_data["year"] == 2020, "production"] = 0.0

    result = get_annual_growth(sample_crop_data)

    assert pd.isna(result.iloc[1]["growth"])


# Check that falling production results in negative growth.
def test_annual_growth_decline() -> None:
    data = pd.DataFrame({"year": [2020, 2021], "production": [100.0, 80.0]})

    result = get_annual_growth(data)

    assert result.iloc[1]["growth"] == pytest.approx(-20.0)


# With only one year there is no previous year for comparison.
def test_annual_growth_single_year() -> None:
    data = pd.DataFrame({"year": [2023], "production": [100.0]})

    result = get_annual_growth(data)

    assert len(result) == 1
    assert pd.isna(result.iloc[0]["growth"])


# Check the correlation matrix shape and values for the sample measurements.
def test_get_correlations(sample_crop_data: pd.DataFrame) -> None:
    result = get_correlations(sample_crop_data)

    columns = ["area_harvested", "yield", "production"]

    assert result.shape == (3, 3)
    assert result.columns.tolist() == columns
    assert result.index.tolist() == columns

    np.testing.assert_allclose(result.to_numpy(), result.to_numpy().T)

    np.testing.assert_allclose(np.diag(result.to_numpy()), np.ones(3))


# Check that perfectly aligned values give a correlation of one.
def test_correlations_perfect_positive() -> None:
    data = pd.DataFrame(
        {
            "area_harvested": [1.0, 2.0, 3.0],
            "yield": [10.0, 20.0, 30.0],
            "production": [100.0, 200.0, 300.0],
        }
    )

    result = get_correlations(data)

    np.testing.assert_allclose(result.to_numpy(), np.ones((3, 3)))


# Check how correlations handle a constant measurement.
def test_correlations_constant_values(sample_crop_data: pd.DataFrame) -> None:
    sample_crop_data["yield"] = 100.0

    result = get_correlations(sample_crop_data)

    assert result["yield"].isna().all()


# Check unusual values using the selected outlier measure.
@pytest.mark.parametrize("column", ["production", "yield", "area_harvested"])
def test_get_outliers(column: str) -> None:
    data = pd.DataFrame(
        {"item": ["Wheat"] * 5, column: [10.0, 10.0, 10.0, 10.0, 1000.0]}
    )

    result = get_outliers(data, column)

    assert len(result) == 1
    assert result.iloc[0][column] == 1000.0


# Check the IQR logic with a small crop group.
def test_outliers_small_group() -> None:
    data = pd.DataFrame({"item": ["Wheat"] * 3, "production": [1.0, 1.0, 1000.0]})

    assert get_outliers(data, "production").empty


# A constant-valued group should not contain unusual IQR observations.
def test_outliers_constant_values() -> None:
    data = pd.DataFrame({"item": ["Wheat"] * 5, "production": [10.0] * 5})

    assert get_outliers(data, "production").empty


# Check that crop-specific bounds do not mix high- and low-scale crops.
def test_outliers_separate_crop_groups() -> None:
    # Use crop-specific distributions so an inherently high-producing crop is not
    # mistaken for a systematic anomaly.
    data = pd.DataFrame(
        {
            "item": ["Wheat"] * 5 + ["Rice"] * 5,
            "production": [10.0] * 4 + [100.0] + [1000.0] * 5,
        }
    )

    result = get_outliers(data, "production")

    assert len(result) == 1
    assert result.iloc[0]["item"] == "Wheat"
    assert result.iloc[0]["production"] == 100.0


# Consistent production and yield values should not be flagged.
def test_yield_discrepancies_consistent(analytical_crop_data: pd.DataFrame) -> None:
    result = get_yield_discrepancies(analytical_crop_data)

    assert result.empty


# Check which discrepancies exceed the configured percentage threshold.
@pytest.mark.parametrize(
    "production, expected_count",
    [(96.0, 0), (95.0, 0), (94.0, 1), (105.0, 0), (106.0, 1)],
)
def test_yield_discrepancy_threshold(production: float, expected_count: int) -> None:
    data = pd.DataFrame(
        {"area_harvested": [100.0], "yield": [1000.0], "production": [production]}
    )

    result = get_yield_discrepancies(data)

    assert len(result) == expected_count


# Compare the calculated yield and percentage difference with known values.
def test_yield_discrepancy_calculation() -> None:
    # Eighty tonnes from 100 hectares implies 800 kg/ha, which differs from the
    # reported 1,000 kg/ha.
    data = pd.DataFrame(
        {"area_harvested": [100.0], "yield": [1000.0], "production": [80.0]}
    )

    result = get_yield_discrepancies(data)

    assert len(result) == 1
    assert result.iloc[0]["calculated_yield"] == pytest.approx(800.0)
    assert result.iloc[0]["difference_percent"] == pytest.approx(20.0)


# Check how the discrepancy review handles a reported yield of zero.
def test_yield_discrepancy_zero_reported_yield() -> None:
    data = pd.DataFrame(
        {"area_harvested": [100.0], "yield": [0.0], "production": [10.0]}
    )

    result = get_yield_discrepancies(data)

    assert len(result) == 1
    assert pd.isna(result.iloc[0]["difference_percent"])


# Check the discrepancy review when production is zero.
def test_yield_discrepancy_zero_production() -> None:
    data = pd.DataFrame(
        {"area_harvested": [100.0], "yield": [0.0], "production": [0.0]}
    )

    assert get_yield_discrepancies(data).empty


# Confirm the yield review does not add fields to the original data.
def test_yield_discrepancy_preserves_original(
    analytical_crop_data: pd.DataFrame,
) -> None:
    original = analytical_crop_data.copy(deep=True)

    get_yield_discrepancies(analytical_crop_data)

    pd.testing.assert_frame_equal(analytical_crop_data, original)


# Compare the production formula with known area and yield examples.
@pytest.mark.parametrize(
    "area, crop_yield, expected",
    [
        (1000.0, 3500.0, 3500.0),
        (100.0, 2000.0, 200.0),
        (36462.0, 1743.2, 63560.5584),
        (100.0, 0.0, 0.0),
        (0.5, 2000.0, 1.0),
    ],
)
def test_formula_production(area: float, crop_yield: float, expected: float) -> None:
    result = calculate_formula_production(area, crop_yield)

    assert result == pytest.approx(expected)


# Check that invalid area or yield inputs are rejected.
@pytest.mark.parametrize(
    "area, crop_yield",
    [
        (0.0, 1000.0),
        (-1.0, 1000.0),
        (100.0, -1.0),
        (np.inf, 1000.0),
        (100.0, np.inf),
        (np.nan, 1000.0),
        (100.0, np.nan),
    ],
)
def test_formula_invalid_inputs(area: float, crop_yield: float) -> None:
    with pytest.raises(ValueError):
        calculate_formula_production(area, crop_yield)


# Check the feature values sent to the mock model and its returned prediction.
def test_predict_production(mock_model: MagicMock) -> None:
    result = predict_production(mock_model, "India", "Wheat", 2023, 1000.0, 3500.0)

    assert result == pytest.approx(3500.0)

    mock_model.predict.assert_called_once()

    inputs = mock_model.predict.call_args.args[0]

    assert inputs.columns.tolist() == FEATURES
    assert inputs.iloc[0]["area"] == "India"
    assert inputs.iloc[0]["item"] == "Wheat"
    assert inputs.iloc[0]["year"] == 2023
    assert inputs.iloc[0]["area_harvested"] == 1000.0
    assert inputs.iloc[0]["yield"] == 3500.0


# Reject missing crop or area names before calling the model.
@pytest.mark.parametrize("area, item", [("", "Wheat"), ("India", ""), (" ", "Wheat")])
def test_predict_blank_text(mock_model: MagicMock, area: str, item: str) -> None:
    with pytest.raises(ValueError, match="Area and crop"):
        predict_production(mock_model, area, item, 2023, 1000.0, 3500.0)

    mock_model.predict.assert_not_called()


# Check that invalid numeric prediction inputs are rejected.
@pytest.mark.parametrize(
    "area_harvested, crop_yield", [(0.0, 3500.0), (1000.0, -1.0), (np.inf, 3500.0)]
)
def test_predict_invalid_measurements(
    mock_model: MagicMock, area_harvested: float, crop_yield: float
) -> None:
    with pytest.raises(ValueError):
        predict_production(
            mock_model, "India", "Wheat", 2023, area_harvested, crop_yield
        )

    mock_model.predict.assert_not_called()


# Check that the prediction year must be a valid integer.
@pytest.mark.parametrize("year", [2023.5, np.inf, np.nan])
def test_predict_invalid_year(mock_model: MagicMock, year: Any) -> None:
    with pytest.raises(ValueError, match="Year must be an integer"):
        predict_production(mock_model, "India", "Wheat", year, 1000.0, 3500.0)

    mock_model.predict.assert_not_called()


# Check that invalid model outputs do not appear as usable predictions.
@pytest.mark.parametrize("prediction", [-1.0, np.inf, -np.inf, np.nan])
def test_invalid_model_prediction(mock_model: MagicMock, prediction: float) -> None:
    mock_model.predict.return_value = np.array([prediction])

    with pytest.raises(ValueError, match="Invalid model prediction"):
        predict_production(mock_model, "India", "Wheat", 2023, 1000.0, 3500.0)


# Confirm that a valid zero prediction is accepted.
def test_zero_model_prediction(mock_model: MagicMock) -> None:
    mock_model.predict.return_value = np.array([0.0])

    result = predict_production(mock_model, "India", "Wheat", 2023, 1000.0, 0.0)

    assert result == 0.0


# Check loading a saved model with the expected features.
def test_load_prediction_model(tmp_path: Path, mock_model: MagicMock) -> None:
    path = tmp_path / "model.pkl"
    path.touch()

    load_prediction_model.clear()

    with patch.object(joblib, "load", return_value=mock_model):
        result = load_prediction_model(path, path.stat().st_mtime_ns)

    assert result is mock_model

    load_prediction_model.clear()


# Check the error when the saved model file is unavailable.
def test_load_prediction_model_missing(tmp_path: Path) -> None:
    load_prediction_model.clear()

    with pytest.raises(FileNotFoundError, match="Model not found"):
        load_prediction_model(tmp_path / "missing.pkl", 0)


# Reject model artifacts whose input features do not match the application.
def test_load_prediction_model_wrong_features(
    tmp_path: Path, mock_model: MagicMock
) -> None:
    path = tmp_path / "invalid_model.pkl"
    path.touch()

    mock_model.feature_names_in_ = np.array(["wrong_feature"])

    load_prediction_model.clear()

    with patch.object(joblib, "load", return_value=mock_model):
        with pytest.raises(ValueError, match="Unexpected model"):
            load_prediction_model(path, path.stat().st_mtime_ns)

    load_prediction_model.clear()


# Identical MySQL and CSV data should pass the consistency check.
def test_verify_source_data_identical(analytical_crop_data: pd.DataFrame) -> None:
    verify_source_data(analytical_crop_data.copy(), analytical_crop_data)


# Row order alone should not affect the source consistency check.
def test_verify_source_data_different_order(analytical_crop_data: pd.DataFrame) -> None:
    # MySQL and the CSV may return the same records in different orders.
    shuffled = analytical_crop_data.sample(frac=1, random_state=42)

    verify_source_data(shuffled, analytical_crop_data)


# Check that an absent record causes a consistency failure.
def test_verify_source_data_missing_record(analytical_crop_data: pd.DataFrame) -> None:
    with pytest.raises(AssertionError):
        verify_source_data(analytical_crop_data.iloc[:-1], analytical_crop_data)


# Detect a changed analytical value between the two data sources.
def test_verify_source_data_mismatch(analytical_crop_data: pd.DataFrame) -> None:
    changed = analytical_crop_data.copy()

    changed.loc[0, "production"] = 2.0
    changed.loc[0, "productivity_ratio"] = 0.2

    with pytest.raises(AssertionError):
        verify_source_data(changed, analytical_crop_data)


# Check that invalid source data is rejected before comparison.
def test_verify_source_data_invalid(analytical_crop_data: pd.DataFrame) -> None:
    changed = analytical_crop_data.drop(columns=["yield"])

    with pytest.raises(ValueError):
        verify_source_data(changed, analytical_crop_data)


# Use a mock connection to verify database loading and cleanup.
def test_load_mysql_data(analytical_crop_data: pd.DataFrame) -> None:
    connection = MagicMock()
    cursor = connection.cursor.return_value

    cursor.fetchall.return_value = list(
        analytical_crop_data[COLUMNS].itertuples(index=False, name=None)
    )

    with patch("mysql.connector.connect", return_value=connection) as connect:
        result = load_mysql_data("test_password")

    pd.testing.assert_frame_equal(
        result, analytical_crop_data[COLUMNS], check_dtype=False
    )

    assert connect.call_args.kwargs["password"] == "test_password"
    assert connect.call_args.kwargs["database"] == "crop_production_db"

    cursor.execute.assert_called_once()
    cursor.close.assert_called_once()
    connection.close.assert_called_once()


# Check how the loader handles an unsuccessful connection.
def test_load_mysql_connection_failure() -> None:
    with patch(
        "mysql.connector.connect", side_effect=RuntimeError("Connection failed")
    ):
        with pytest.raises(RuntimeError, match="Connection failed"):
            load_mysql_data("test_password")


# Ensure query failures are raised and resources are cleaned up.
def test_load_mysql_query_failure() -> None:
    # Simulate a query failure without needing a live database; verify resource
    # cleanup on the error path.
    connection = MagicMock()
    cursor = connection.cursor.return_value

    cursor.execute.side_effect = RuntimeError("Query failed")

    with patch("mysql.connector.connect", return_value=connection):
        with pytest.raises(RuntimeError, match="Query failed"):
            load_mysql_data("test_password")

    cursor.close.assert_called_once()
    connection.close.assert_called_once()


# Check that selected areas, crops and years are restored to defaults.
def test_reset_filters() -> None:
    state: dict[str, Any] = {
        "filter_areas": ["India"],
        "filter_items": ["Wheat"],
        "filter_years": (2020, 2022),
        "other_value": "keep",
    }

    with patch("streamlit_app.st.session_state", state):
        reset_filters(2019, 2023)

    assert state == {
        "filter_areas": [],
        "filter_items": [],
        "filter_years": (2019, 2023),
        "other_value": "keep",
    }


# Check that reset also works with an empty session state.
def test_reset_filters_empty_state() -> None:
    state: dict[str, Any] = {}

    with patch("streamlit_app.st.session_state", state):
        reset_filters(2019, 2023)

    assert state == {
        "filter_areas": [],
        "filter_items": [],
        "filter_years": (2019, 2023),
    }


# Check that the dashboard passes the expected CSV to its download control.
def test_show_download(sample_crop_data: pd.DataFrame) -> None:
    with patch("streamlit_app.st.download_button") as button:
        show_download(sample_crop_data, "test.csv")

    button.assert_called_once()

    arguments = button.call_args.kwargs

    assert arguments["file_name"] == "test.csv"
    assert arguments["mime"] == "text/csv"
    assert arguments["data"] == (sample_crop_data.to_csv(index=False).encode("utf-8"))


# Check the dashboard response when no report files are available.
def test_show_reports_empty_folder(tmp_path: Path) -> None:
    with (
        patch("streamlit_app.OUTPUT_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.warning") as warning,
    ):
        show_reports()

    warning.assert_called_once_with("No reports are available.")


# Verify the rendering of a saved text report.
def test_show_reports_text(tmp_path: Path) -> None:
    path = tmp_path / "validation_report.txt"
    path.write_text("All tests passed", encoding="utf-8")

    with (
        patch("streamlit_app.OUTPUT_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.selectbox", return_value=path.name),
        patch("streamlit_app.st.code") as display,
        patch("streamlit_app.st.download_button") as button,
    ):
        show_reports()

    display.assert_called_once_with("All tests passed", language="text")

    assert button.call_args.kwargs["data"] == path.read_bytes()
    assert button.call_args.kwargs["mime"] == "text/plain"


# Check that a saved CSV report is displayed correctly.
def test_show_reports_csv(tmp_path: Path, sample_crop_data: pd.DataFrame) -> None:
    path = tmp_path / "crop_report.csv"
    sample_crop_data.to_csv(path, index=False)

    with (
        patch("streamlit_app.OUTPUT_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.selectbox", return_value=path.name),
        patch("streamlit_app.st.dataframe") as display,
        patch("streamlit_app.st.download_button") as button,
    ):
        show_reports()

    result = display.call_args.args[0]

    pd.testing.assert_frame_equal(result, sample_crop_data)

    assert button.call_args.kwargs["mime"] == "text/csv"
    assert button.call_args.kwargs["data"] == path.read_bytes()


# Check that the audit-only page restricts its report list.
def test_show_reports_audit_only(tmp_path: Path) -> None:
    audit = tmp_path / "cleaning_audit.txt"
    audit.write_text("Audit completed", encoding="utf-8")

    other = tmp_path / "general_report.txt"
    other.write_text("General report", encoding="utf-8")

    with (
        patch("streamlit_app.OUTPUT_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.selectbox", return_value=audit.name) as selectbox,
        patch("streamlit_app.st.code"),
        patch("streamlit_app.st.download_button"),
    ):
        show_reports(audit_only=True)

    options = selectbox.call_args.args[1]

    assert audit.name in options
    assert other.name not in options


# Check the geographical page and its chart and mapping outputs.
def test_geographical_analysis(tmp_path: Path, sample_crop_data: pd.DataFrame) -> None:
    mapping = pd.DataFrame({"area": ["India", "Malaysia"], "iso_code": ["IND", "MYS"]})

    mapping.to_csv(tmp_path / "geographical_mapping_audit.csv", index=False)

    with (
        patch("streamlit_app.VISUAL_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.plotly_chart") as chart,
        patch("streamlit_app.st.caption") as caption,
        patch("streamlit_app.st.dataframe"),
        patch("streamlit_app.show_download"),
    ):
        show_geographical_analysis(sample_crop_data)

    assert chart.call_count == 5

    caption.assert_called_once_with("Mapped areas: 2/2")

    production_map = chart.call_args_list[3].args[0]
    yield_map = chart.call_args_list[4].args[0]

    assert set(production_map.data[0].locations) == {"IND", "MYS"}
    assert set(yield_map.data[0].locations) == {"IND", "MYS"}


# Check the page when a geographical mapping file is unavailable.
def test_geographical_analysis_missing_mapping(
    tmp_path: Path, sample_crop_data: pd.DataFrame
) -> None:
    with (
        patch("streamlit_app.VISUAL_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.plotly_chart") as chart,
        patch("streamlit_app.st.warning") as warning,
        patch("streamlit_app.st.dataframe"),
        patch("streamlit_app.show_download"),
    ):
        show_geographical_analysis(sample_crop_data)

    assert chart.call_count == 3

    warning.assert_called_once_with("Geographical mapping audit is unavailable.")


# Check the page when the mapping file is invalid.
def test_geographical_analysis_invalid_mapping(
    tmp_path: Path, sample_crop_data: pd.DataFrame
) -> None:
    pd.DataFrame({"wrong_column": ["India"]}).to_csv(
        tmp_path / "geographical_mapping_audit.csv", index=False
    )

    with (
        patch("streamlit_app.VISUAL_FOLDER", tmp_path),
        patch("streamlit_app.st.header"),
        patch("streamlit_app.st.plotly_chart"),
        patch("streamlit_app.st.warning") as warning,
        patch("streamlit_app.st.dataframe"),
        patch("streamlit_app.show_download"),
    ):
        show_geographical_analysis(sample_crop_data)

    warning.assert_called_once_with("Geographical mapping columns are missing.")


# Compare only groups that exist in both endpoint years.
def test_endpoint_growth_comparable_groups() -> None:
    data = pd.DataFrame(
        {
            "item": ["Rice", "Rice", "Wheat", "Maize"],
            "year": [2019, 2023, 2019, 2023],
            "area_harvested": [10, 20, 10, 10],
            "production": [20, 60, 1, 9],
        }
    )
    out = get_endpoint_growth(data, "item")
    assert out["item"].tolist() == ["Rice"]
    assert out["production_growth_pct"].iloc[0] == pytest.approx(200)
    assert out["yield_growth_pct"].iloc[0] == pytest.approx(50)


# Check undefined endpoint growth for zero baselines and a single year.
def test_endpoint_growth_zero_baseline_and_single_year() -> None:
    # Check both edge cases where a meaningful comparison cannot be made.
    data = pd.DataFrame(
        {
            "area": ["India", "India"],
            "year": [2019, 2020],
            "area_harvested": [10, 20],
            "production": [0, 2],
        }
    )
    out = get_endpoint_growth(data, "area")
    assert np.isnan(out["production_growth_pct"].iloc[0])
    assert np.isnan(out["yield_growth_pct"].iloc[0])
    assert get_endpoint_growth(data.iloc[:1], "area").empty


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    raise SystemExit(pytest.main([__file__, "-v"]))


if __name__ == "__main__":
    main()
