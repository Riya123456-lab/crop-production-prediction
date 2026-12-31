"""
data_cleaning_unittest.py

Unit tests for data_cleaning_processing.py.

These tests use small dummy datasets instead of the real dataset.
"""

from pathlib import Path

import pandas as pd
import pytest

from data_cleaning_processing import (
    clean_crop_dataset,
    clean_column_names,
    keep_selected_columns,
    remove_missing_rows,
    convert_to_numeric,
    find_required_values,
    filter_column_values,
    pivot_table_data,
    remove_duplicate_rows,
    keep_positive_rows,
    create_ratio_column,
    change_column_type,
    save_dataframe,
)


def create_dummy_data():
    """Create a small crop dataset for testing."""

    # Three deliberately small records let us verify row counts and arithmetic by
    # hand.
    test_data = pd.DataFrame(
        {
            "area": ["Testland", "Testland", "Testland"],
            "item": ["Wheat", "Rice", "Corn"],
            "year": [2020, 2021, 2022],
            "production": [20, 15, 30],
            "area_harvested": [10, 5, 10],
        }
    )

    return test_data


def test_clean_column_names():
    """Test column name cleaning."""

    test_data = pd.DataFrame(
        {"Area Name": [1], "Crop (Type)": [2], "Production Value": [3]}
    )

    result = clean_column_names(test_data)

    assert list(result.columns) == ["area_name", "crop_type", "production_value"]


def test_keep_selected_columns():
    """Test keeping selected dataframe columns."""

    test_data = create_dummy_data()

    result = keep_selected_columns(
        data=test_data, columns_to_keep=["area", "item", "year"]
    )

    assert list(result.columns) == ["area", "item", "year"]

    assert len(result) == 3


def test_keep_selected_columns_missing_column():
    """Test missing column validation."""

    test_data = create_dummy_data()

    with pytest.raises(ValueError):
        keep_selected_columns(
            data=test_data, columns_to_keep=["area", "missing_column"]
        )


def test_remove_missing_rows():
    """Test removing rows containing missing values."""

    # Only the first row has both required fields; the other two should disappear.
    test_data = pd.DataFrame(
        {"area": ["Testland", None, "FarmLand"], "production": [20, 30, None]}
    )

    result = remove_missing_rows(
        data=test_data, required_columns=["area", "production"]
    )

    assert len(result) == 1

    assert result.iloc[0]["area"] == "Testland"

    assert result.iloc[0]["production"] == 20


def test_remove_missing_rows_missing_column():
    """Test missing column validation."""

    test_data = pd.DataFrame({"area": ["Testland"]})

    with pytest.raises(ValueError):
        remove_missing_rows(data=test_data, required_columns=["area", "production"])


def test_convert_to_numeric():
    """Test conversion of text values into numbers."""

    test_data = pd.DataFrame(
        {"year": ["2020", "2021", "2022"], "value": ["10", "20", "30"]}
    )

    result = convert_to_numeric(data=test_data, numeric_columns=["year", "value"])

    assert result["year"].tolist() == [2020, 2021, 2022]

    assert result["value"].tolist() == [10, 20, 30]


def test_convert_invalid_text_to_numeric():
    """Test invalid numeric values."""

    # Include an invalid value to exercise coercion rather than only valid numeric
    # strings.
    test_data = pd.DataFrame({"value": ["10", "invalid", "30"]})

    result = convert_to_numeric(data=test_data, numeric_columns=["value"])

    assert len(result) == 2

    assert result["value"].tolist() == [10, 30]


def test_convert_numeric_with_missing_values():
    """Test numeric conversion when NaN is present."""

    test_data = pd.DataFrame({"value": ["10", None, "30"]})

    result = convert_to_numeric(data=test_data, numeric_columns=["value"])

    assert len(result) == 2

    assert result["value"].tolist() == [10, 30]


def test_convert_to_numeric_empty_dataframe():
    """Test numeric conversion with an empty dataframe."""

    test_data = pd.DataFrame({"value": pd.Series(dtype="float64")})

    result = convert_to_numeric(data=test_data, numeric_columns=["value"])

    assert result.empty


def test_find_required_values_case_insensitive():
    """Test case-insensitive value matching."""

    # The lookup should find equivalent labels without requiring the caller to know
    # the source capitalization.
    test_data = pd.DataFrame({"element": ["Area harvested", "Yield", "Production"]})

    result = find_required_values(
        data=test_data,
        column_name="element",
        required_values=["area harvested", "YIELD", "production"],
    )

    assert result == ["Area harvested", "Yield", "Production"]


def test_filter_column_values():
    """Test filtering selected values."""

    test_data = pd.DataFrame(
        {
            "element": ["Area harvested", "Yield", "Production", "Other"],
            "value": [10, 2000, 20, 999],
        }
    )

    result = filter_column_values(
        data=test_data,
        column_name="element",
        required_values=["Area harvested", "Yield", "Production"],
    )

    assert len(result) == 3

    assert "Other" not in result["element"].tolist()


def test_filter_column_values_missing_value():
    """Test missing required value validation."""

    test_data = pd.DataFrame({"element": ["Yield", "Production"]})

    with pytest.raises(ValueError):
        filter_column_values(
            data=test_data,
            column_name="element",
            required_values=["Area harvested", "Yield", "Production"],
        )


def test_pivot_table_data():
    """Test converting element rows into columns."""

    test_data = pd.DataFrame(
        {
            "area": ["Testland", "Testland", "Testland"],
            "item": ["Wheat", "Wheat", "Wheat"],
            "year": [2020, 2020, 2020],
            "element": ["Area harvested", "Yield", "Production"],
            "value": [10, 2000, 20],
        }
    )

    result = pivot_table_data(
        data=test_data,
        index_columns=["area", "item", "year"],
        column_name="element",
        value_column="value",
        aggregation="sum",
    )

    assert len(result) == 1

    assert result.iloc[0]["Area harvested"] == 10

    assert result.iloc[0]["Yield"] == 2000

    assert result.iloc[0]["Production"] == 20


def test_pivot_invalid_aggregation():
    """Test invalid pivot aggregation."""

    test_data = pd.DataFrame(
        {"area": ["Testland"], "element": ["Production"], "value": [20]}
    )

    with pytest.raises(ValueError):
        pivot_table_data(
            data=test_data,
            index_columns=["area"],
            column_name="element",
            value_column="value",
            aggregation="wrong_method",
        )


def test_remove_duplicate_rows():
    """Test duplicate row removal."""

    test_data = pd.DataFrame(
        {"area": ["Testland", "Testland", "FarmLand"], "production": [20, 20, 30]}
    )

    result = remove_duplicate_rows(test_data)

    assert len(result) == 2


def test_keep_positive_rows():
    """Test filtering positive values."""

    test_data = pd.DataFrame(
        {"production": [20, 0, -5, 30], "yield": [100, 200, 300, 400]}
    )

    result = keep_positive_rows(
        data=test_data, columns_to_check=["production", "yield"]
    )

    assert result["production"].tolist() == [20, 30]


def test_keep_positive_rows_returns_empty_dataframe():
    """Test filtering when no positive values remain."""

    test_data = pd.DataFrame({"production": [0, -10, -20]})

    result = keep_positive_rows(data=test_data, columns_to_check=["production"])

    assert result.empty


def test_create_ratio_column():
    """Test ratio calculation."""

    test_data = pd.DataFrame({"production": [20, 15], "area_harvested": [10, 5]})

    result = create_ratio_column(
        data=test_data,
        numerator="production",
        denominator="area_harvested",
        new_column="productivity_ratio",
    )

    assert result["productivity_ratio"].tolist() == [2.0, 3.0]


def test_create_ratio_with_zero_denominator():
    """Test zero denominator validation."""

    # A zero harvested area would make the ratio undefined, so check that the error is
    # raised.
    test_data = pd.DataFrame({"production": [20], "area_harvested": [0]})

    with pytest.raises(ValueError):
        create_ratio_column(
            data=test_data,
            numerator="production",
            denominator="area_harvested",
            new_column="productivity_ratio",
        )


def test_create_ratio_missing_column():
    """Test missing ratio column validation."""

    test_data = pd.DataFrame({"production": [20]})

    with pytest.raises(ValueError):
        create_ratio_column(
            data=test_data,
            numerator="production",
            denominator="area_harvested",
            new_column="productivity_ratio",
        )


def test_change_column_type():
    """Test changing a column datatype."""

    test_data = pd.DataFrame({"year": [2020.0, 2021.0, 2022.0]})

    result = change_column_type(data=test_data, column_name="year", data_type=int)

    assert result["year"].dtype.kind in ["i", "u"]


def test_change_column_type_missing_column():
    """Test missing column during datatype conversion."""

    test_data = pd.DataFrame({"value": [10]})

    with pytest.raises(ValueError):
        change_column_type(data=test_data, column_name="year", data_type=int)


def test_save_dataframe(tmp_path):
    """Test saving a dataframe as CSV."""

    test_data = pd.DataFrame({"item": ["Wheat", "Rice"], "production": [20, 15]})

    output_path = save_dataframe(
        data=test_data, output_folder=tmp_path, file_name="test_output.csv"
    )

    # Check that the file was created.
    assert output_path.exists()

    # Read the saved file again.
    saved_data = pd.read_csv(output_path)

    # Check that the saved data is correct.
    assert len(saved_data) == 2

    assert saved_data["production"].tolist() == [20, 15]


def test_empty_dataframe():
    """Test handling of an empty dataframe."""

    test_data = pd.DataFrame()

    result = remove_duplicate_rows(test_data)

    assert result.empty


def test_original_dataframe_not_changed():
    """Test that reusable functions do not change original data."""

    # A caller may reuse the input after cleaning. Check that the helper has not
    # altered it in place.
    test_data = pd.DataFrame({"production": [20], "area_harvested": [10]})

    create_ratio_column(
        data=test_data,
        numerator="production",
        denominator="area_harvested",
        new_column="productivity_ratio",
    )

    assert "productivity_ratio" not in test_data.columns


# Build the three long-format measurements for one sample crop observation.
def make_crop_rows(
    item="Wheat",
    area="India",
    year=2023,
    harvested=100,
    crop_yield=2000,
    production=200,
):
    return [
        [area, item, "Area harvested", year, "ha", harvested],
        [area, item, "Yield", year, "kg/ha", crop_yield],
        [area, item, "Production", year, "t", production],
    ]


# Write a temporary workbook and run the real cleaning pipeline on it.
def run_sample_cleaning(tmp_path, rows):
    # Use pytest's temporary directory so each pipeline test can write a realistic
    # workbook without touching the project dataset.
    data = pd.DataFrame(
        rows, columns=["Area", "Item", "Element", "Year", "Unit", "Value"]
    )
    data.to_excel(tmp_path / "FAOSTAT_data.xlsx", index=False)
    audit = tmp_path / "audit"
    return clean_crop_dataset(tmp_path, audit), audit


# Read a specific count from the generated cleaning audit.
def get_audit_count(audit, check):
    data = pd.read_csv(audit / "cleaning_audit.csv")
    return int(data.loc[data["check"] == check, "count"].iloc[0])


# Confirm that the pipeline accepts the expected hectares, kg/ha and tonnes.
def test_pipeline_valid_units(tmp_path):
    # These measurements belong to the same crop and year, so the pivot should produce
    # exactly one row.
    result, _ = run_sample_cleaning(tmp_path, make_crop_rows())
    assert len(result) == 1
    assert result.iloc[0]["production"] == 200
    assert result.iloc[0]["yield"] == 2000
    assert result.iloc[0]["area_harvested"] == 100


# Ensure records using unsupported units are flagged instead of mixed with valid values.
def test_pipeline_unsupported_units(tmp_path):
    # The extra kilogram record must not be added to the production value measured in
    # tonnes.
    rows = make_crop_rows() + [["India", "Wheat", "Production", 2023, "kg", 999]]
    result, audit = run_sample_cleaning(tmp_path, rows)
    assert len(result) == 1
    assert result.iloc[0]["production"] == 200
    assert get_audit_count(audit, "unsupported_element_or_unit_rows") == 1


# Confirm that unrelated measurement types do not enter the cleaned data.
def test_pipeline_unsupported_elements(tmp_path):
    rows = make_crop_rows() + [["India", "Wheat", "Temperature", 2023, "C", 30]]
    result, audit = run_sample_cleaning(tmp_path, rows)
    assert len(result) == 1
    assert get_audit_count(audit, "unsupported_element_or_unit_rows") == 1


# Check that duplicate source measurements are not counted twice.
def test_pipeline_duplicate_measurements(tmp_path):
    rows = make_crop_rows()
    rows.append(rows[2].copy())
    result, audit = run_sample_cleaning(tmp_path, rows)
    assert len(result) == 1
    assert result.iloc[0]["production"] == 200
    assert get_audit_count(audit, "duplicate_measurements_removed") == 1


# Check that conflicting measurements are excluded and audited.
def test_pipeline_conflicting_measurements(tmp_path):
    # Two different values for the same crop, year and element are not ordinary
    # duplicates.
    rows = make_crop_rows() + [["India", "Wheat", "Production", 2023, "t", 300]]
    with pytest.raises(ValueError, match="Conflicting measurements"):
        run_sample_cleaning(tmp_path, rows)


# Check that crop observations missing a required measurement are excluded.
def test_pipeline_incomplete_records(tmp_path):
    result, audit = run_sample_cleaning(
        tmp_path, make_crop_rows() + make_crop_rows(item="Rice")[:2]
    )
    assert len(result) == 1
    assert result.iloc[0]["item"] == "Wheat"
    assert get_audit_count(audit, "incomplete_crop_records_removed") == 1


# Reject zero harvested area because the productivity ratio would be undefined.
def test_pipeline_zero_area(tmp_path):
    rows = make_crop_rows() + make_crop_rows(
        item="Rice", harvested=0, crop_yield=0, production=0
    )
    result, audit = run_sample_cleaning(tmp_path, rows)
    assert len(result) == 1
    assert get_audit_count(audit, "zero_area_records_removed") == 1


# Retain valid zero-production observations instead of treating them as missing.
def test_pipeline_zero_production(tmp_path):
    # Zero output is legitimate when the harvested area is positive; do not lose those
    # observations.
    result, audit = run_sample_cleaning(
        tmp_path, make_crop_rows(crop_yield=0, production=0)
    )
    assert len(result) == 1
    assert result.iloc[0]["production"] == 0
    assert result.iloc[0]["productivity_ratio"] == 0
    assert get_audit_count(audit, "zero_production_records_retained") == 1


# Check that negative measurements are excluded during cleaning.
def test_pipeline_negative_values(tmp_path):
    result, audit = run_sample_cleaning(
        tmp_path, make_crop_rows() + make_crop_rows(item="Rice", production=-100)
    )
    assert len(result) == 1
    assert get_audit_count(audit, "invalid_numeric_rows_removed") == 1


# Check that infinite measurements do not pass cleaning.
def test_pipeline_infinite_values(tmp_path):
    result, audit = run_sample_cleaning(
        tmp_path,
        make_crop_rows() + make_crop_rows(item="Rice", production=float("inf")),
    )
    assert len(result) == 1
    assert get_audit_count(audit, "invalid_numeric_rows_removed") == 1


# Check that a non-integer year cannot become a crop-year record.
def test_pipeline_fractional_year(tmp_path):
    result, audit = run_sample_cleaning(
        tmp_path, make_crop_rows() + make_crop_rows(item="Rice", year=2023.5)
    )
    assert len(result) == 1
    assert get_audit_count(audit, "invalid_numeric_rows_removed") == 3


# Reject invalid year values during the cleaning process.
def test_pipeline_invalid_year(tmp_path):
    result, audit = run_sample_cleaning(
        tmp_path, make_crop_rows() + make_crop_rows(item="Rice", year=10000)
    )
    assert len(result) == 1
    assert get_audit_count(audit, "invalid_numeric_rows_removed") == 3


# Check that a mismatch between reported and calculated yield is recorded.
def test_pipeline_yield_discrepancy(tmp_path):
    # A discrepancy is an audit flag, not evidence that the reported measurement must
    # be deleted.
    result, audit = run_sample_cleaning(tmp_path, make_crop_rows(production=250))
    assert len(result) == 1
    assert get_audit_count(audit, "yield_discrepancies_flagged") == 1
    report = pd.read_csv(audit / "yield_discrepancies.csv")
    assert report.iloc[0]["calculated_yield"] == pytest.approx(2500)
    assert report.iloc[0]["relative_difference_pct"] == pytest.approx(25)


# Use a small difference to check that rounding is not incorrectly flagged.
def test_pipeline_yield_tolerance(tmp_path):
    _, audit = run_sample_cleaning(tmp_path, make_crop_rows(production=205))
    assert get_audit_count(audit, "yield_discrepancies_flagged") == 0


# Check how a zero reported yield with positive production is audited.
def test_pipeline_zero_yield_discrepancy(tmp_path):
    _, audit = run_sample_cleaning(tmp_path, make_crop_rows(crop_yield=0))
    assert get_audit_count(audit, "yield_discrepancies_flagged") == 1


# Check that the pipeline writes the cleaning audit file.
def test_pipeline_cleaning_audit_file(tmp_path):
    _, audit = run_sample_cleaning(tmp_path, make_crop_rows())
    assert (audit / "cleaning_audit.csv").exists()
    assert get_audit_count(audit, "original_rows") == 3
    assert get_audit_count(audit, "final_rows") == 1


# Check that conflicting source measurements appear in the exported report.
def test_pipeline_conflict_report(tmp_path):
    rows = make_crop_rows() + [["India", "Wheat", "Production", 2023, "t", 300]]
    with pytest.raises(ValueError, match="Conflicting measurements"):
        run_sample_cleaning(tmp_path, rows)
    report = pd.read_csv(tmp_path / "audit" / "conflicting_measurements.csv")
    assert len(report) == 2


# Verify that the yield discrepancy report is generated.
def test_pipeline_yield_report(tmp_path):
    _, audit = run_sample_cleaning(tmp_path, make_crop_rows())
    report = pd.read_csv(audit / "yield_discrepancies.csv")
    assert report.empty
    assert "calculated_yield" in report.columns
    assert "relative_difference_pct" in report.columns


# Confirm the cleaned file has the expected analytical column layout.
def test_pipeline_final_columns(tmp_path):
    result, _ = run_sample_cleaning(tmp_path, make_crop_rows())
    assert list(result.columns) == [
        "area",
        "item",
        "year",
        "area_harvested",
        "yield",
        "production",
        "productivity_ratio",
    ]
    assert result.isna().sum().sum() == 0


# Run a small source workbook through the full cleaning workflow.
def test_pipeline_end_to_end(tmp_path):
    # Exercise the whole workbook-to-record pipeline rather than only isolated helper
    # calls.
    rows = make_crop_rows() + make_crop_rows(
        item="Rice", harvested=50, crop_yield=3000, production=150
    )
    result, audit = run_sample_cleaning(tmp_path, rows)
    assert len(result) == 2
    assert result["production"].sum() == 350
    assert result["area_harvested"].sum() == 150
    assert result.loc[result["item"] == "Wheat", "productivity_ratio"].iloc[0] == 2
    assert result.loc[result["item"] == "Rice", "productivity_ratio"].iloc[0] == 3
    assert get_audit_count(audit, "original_rows") == 6
    assert get_audit_count(audit, "final_rows") == 2
    assert get_audit_count(audit, "yield_discrepancies_flagged") == 0


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    """Run all data cleaning unit tests."""
    raise SystemExit(pytest.main([str(Path(__file__).resolve()), "-v"]))


# Start unit testing when the file is executed directly.
if __name__ == "__main__":
    main()
