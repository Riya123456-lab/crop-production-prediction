"""Unit and edge-case tests for analytical data preparation."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import analysis_data as ad


# Build a controlled set of crop records for the checks below.
def create_sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "area": ["India", "Malaysia", "Australia"],
            "item": ["Rice", "Rice", "Wheat"],
            "year": [2020, 2021, 2022],
            "area_harvested": [100.0, 200.0, 300.0],
            "yield": [2000.0, 2000.0, 2000.0],
            "production": [200.0, 400.0, 600.0],
            "productivity_ratio": [2.0, 2.0, 2.0],
        }
    )


# Create an aggregate and its component regions to test overlap handling.
def create_china_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "area": [
                "China",
                "China, mainland",
                "China, Hong Kong SAR",
                "China, Macao SAR",
                "China, Taiwan Province of",
            ],
            "item": ["Rice"] * 5,
            "year": [2020] * 5,
            "area_harvested": [100.0, 70.0, 10.0, 5.0, 15.0],
            "yield": [2000.0] * 5,
            "production": [200.0, 140.0, 20.0, 10.0, 30.0],
            "productivity_ratio": [2.0] * 5,
        }
    )


# Check that valid sample records pass analytical validation.
def test_valid_data() -> None:
    ad.validate_data(create_sample_data())


# Read a temporary cleaned CSV to check the data loader.
def test_load_cleaned_data(tmp_path: Path) -> None:
    data = create_sample_data()
    path = tmp_path / "sample.csv"
    data.to_csv(path, index=False)

    result = ad.load_cleaned_data(path)

    pd.testing.assert_frame_equal(result, data)


# A missing input file should raise the expected error.
def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ad.load_cleaned_data(tmp_path / "missing.csv")


# Check rejection of datasets lacking a required field.
@pytest.mark.parametrize("column", ad.REQUIRED_COLUMNS)
def test_missing_column(column: str) -> None:
    data = create_sample_data().drop(columns=[column])

    with pytest.raises(ValueError, match="Missing required columns"):
        ad.validate_data(data)


# Check that an empty analytical dataset is rejected.
def test_empty_data() -> None:
    data = create_sample_data().iloc[0:0]

    with pytest.raises(ValueError, match="Dataset is empty"):
        ad.validate_data(data)


# Check rejection of missing required crop values.
def test_missing_values() -> None:
    data = create_sample_data()
    data.loc[0, "production"] = np.nan

    with pytest.raises(ValueError, match="missing values"):
        ad.validate_data(data)


# Check that blank area or crop labels are rejected.
@pytest.mark.parametrize("column", ["area", "item"])
def test_blank_text(column: str) -> None:
    data = create_sample_data()
    data.loc[0, column] = "   "

    with pytest.raises(ValueError, match="Blank values"):
        ad.validate_data(data)


# Check that duplicate analytical observations are rejected.
def test_duplicate_records() -> None:
    data = create_sample_data()
    data = pd.concat([data, data], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        ad.validate_data(data)


# Check that infinite numeric values cannot pass validation.
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_infinite_values(value: float) -> None:
    data = create_sample_data()
    data.loc[0, "production"] = value

    with pytest.raises(ValueError, match="Invalid numeric"):
        ad.validate_data(data)


# Ensure fractional years are not accepted as annual records.
def test_fractional_year() -> None:
    data = create_sample_data()
    data["year"] = data["year"].astype(float)
    data.loc[0, "year"] = 2020.5

    with pytest.raises(ValueError, match="Invalid year"):
        ad.validate_data(data)


# Reject years that are not positive integers.
@pytest.mark.parametrize("year", [0, -2020])
def test_nonpositive_year(year: int) -> None:
    data = create_sample_data()
    data.loc[0, "year"] = year

    with pytest.raises(ValueError, match="Nonpositive year"):
        ad.validate_data(data)


# Check rejection of invalid harvested area values.
@pytest.mark.parametrize("area", [0.0, -100.0])
def test_invalid_harvested_area(area: float) -> None:
    data = create_sample_data()
    data.loc[0, "area_harvested"] = area

    with pytest.raises(ValueError, match="Invalid harvested area"):
        ad.validate_data(data)


# Check that negative crop measurements cannot pass validation.
@pytest.mark.parametrize("column", ["yield", "production", "productivity_ratio"])
def test_negative_measurement(column: str) -> None:
    data = create_sample_data()
    data.loc[0, column] = -10.0

    with pytest.raises(ValueError, match="Negative measurement"):
        ad.validate_data(data)


# Check that an inconsistent ratio fails the analytical checks.
def test_invalid_productivity_ratio() -> None:
    data = create_sample_data()
    data.loc[0, "productivity_ratio"] = 99.0

    with pytest.raises(ValueError, match="Invalid productivity"):
        ad.validate_data(data)


# Preserve a genuine zero-production record through analytical preparation.
def test_zero_production_retained() -> None:
    # A legitimate zero output should survive analytical preparation.
    data = create_sample_data()
    data.loc[0, "production"] = 0.0
    data.loc[0, "yield"] = 0.0
    data.loc[0, "productivity_ratio"] = 0.0

    result = ad.prepare_analysis_data(data)

    assert len(result) == 3
    assert result["production"].eq(0).sum() == 1


# Check that known geographical spelling variants are corrected.
@pytest.mark.parametrize(
    "original, expected",
    [
        ("C te d'Ivoire", "Côte d'Ivoire"),
        ("C\ufffdte d'Ivoire", "Côte d'Ivoire"),
        ("T\ufffdrkiye", "Türkiye"),
        (" India ", "India"),
        ("Malaysia", "Malaysia"),
    ],
)
def test_area_corrections(original: str, expected: str) -> None:
    data = create_sample_data()
    data.loc[0, "area"] = original

    result = ad.correct_area_names(data)

    assert result.loc[0, "area"] == expected


# Check that unresolved geographical replacement characters are rejected.
def test_unresolved_encoding() -> None:
    data = create_sample_data()
    data.loc[0, "area"] = "Unknown\ufffdCountry"

    with pytest.raises(ValueError, match="Unresolved"):
        ad.correct_area_names(data)


# Verify that analytical preparation leaves the cleaned input unchanged.
def test_original_data_preserved() -> None:
    data = create_sample_data()
    data.loc[0, "area"] = "C te d'Ivoire"
    original = data.copy(deep=True)

    ad.prepare_analysis_data(data)

    pd.testing.assert_frame_equal(data, original)


# Detect crop-year keys that become duplicates after spelling correction.
def test_duplicates_after_correction() -> None:
    data = create_sample_data().iloc[[0]].copy()
    data.loc[:, "area"] = "C te d'Ivoire"

    second = data.copy()
    second.loc[:, "area"] = "Côte d'Ivoire"

    combined = pd.concat([data, second], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate"):
        ad.prepare_analysis_data(combined)


# Confirm overlap verification handles data without the China aggregate.
def test_no_china_aggregate() -> None:
    data = create_sample_data()

    assert ad.verify_china_overlap(data) == 0


# Check that a matching aggregate and component total passes overlap verification.
def test_exact_china_overlap() -> None:
    data = create_china_data()

    assert ad.verify_china_overlap(data) == 1


# Allow the small numerical difference permitted by overlap verification.
def test_china_overlap_within_tolerance() -> None:
    # The small simulated difference tests the allowed tolerance without requiring an
    # exact equality.
    data = create_china_data()
    data.loc[0, "production"] = 201.0
    data.loc[0, "productivity_ratio"] = 2.01

    assert ad.verify_china_overlap(data) == 1


# Reject an aggregate that differs beyond the allowed tolerance.
def test_china_overlap_outside_tolerance() -> None:
    # A substantially different aggregate must fail rather than being deleted
    # automatically.
    data = create_china_data()
    data.loc[0, "production"] = 220.0

    with pytest.raises(ValueError, match="exceeds"):
        ad.verify_china_overlap(data)


# Check overlap validation when required component regions are absent.
def test_missing_china_components() -> None:
    data = create_china_data().iloc[[0]].copy()

    with pytest.raises(ValueError, match="no component match"):
        ad.verify_china_overlap(data)


# Check overlap validation when the aggregate crop lacks matching component records.
def test_unmatched_china_crop() -> None:
    data = create_china_data()
    data.loc[0, "item"] = "Wheat"

    with pytest.raises(ValueError, match="no component match"):
        ad.verify_china_overlap(data)


# Check overlap validation when a matching component year is missing.
def test_unmatched_china_year() -> None:
    data = create_china_data()
    data.loc[0, "year"] = 2025

    with pytest.raises(ValueError, match="no component match"):
        ad.verify_china_overlap(data)


# Confirm the verified overlapping total is excluded from the analytical copy.
def test_remove_china_aggregate() -> None:
    result = ad.remove_aggregate_areas(create_china_data())

    assert len(result) == 4
    assert not result["area"].eq("China").any()


# Check that the detailed component regions remain after removing the aggregate.
def test_china_components_retained() -> None:
    result = ad.remove_aggregate_areas(create_china_data())

    expected = {
        "China, mainland",
        "China, Hong Kong SAR",
        "China, Macao SAR",
        "China, Taiwan Province of",
    }

    assert set(result["area"]) == expected


# Check that excluding overlap avoids double-counting production.
def test_production_after_exclusion() -> None:
    data = create_china_data()
    result = ad.prepare_analysis_data(data)

    assert data["production"].sum() == pytest.approx(400.0)
    assert result["production"].sum() == pytest.approx(200.0)


# Check overlap handling when the aggregate production is zero.
def test_zero_china_production() -> None:
    data = create_china_data()
    data["production"] = 0.0
    data["productivity_ratio"] = 0.0

    result = ad.prepare_analysis_data(data)

    assert len(result) == 4
    assert result["production"].eq(0).all()


# Run analytical preparation on a sample and check the resulting records.
def test_prepare_analysis_data() -> None:
    data = pd.concat([create_sample_data(), create_china_data()], ignore_index=True)

    result = ad.prepare_analysis_data(data)

    assert len(result) == 7
    assert list(result.columns) == ad.REQUIRED_COLUMNS
    assert not result["area"].eq("China").any()

    ad.validate_data(result)


# Check the loader and analytical preparation together using a temporary CSV.
def test_load_analysis_data(tmp_path: Path) -> None:
    path = tmp_path / "china.csv"
    create_china_data().to_csv(path, index=False)

    result = ad.load_analysis_data(path)

    assert len(result) == 4


# Check the geographical code lookup against the expected code.
@pytest.mark.parametrize("area, code", list(ad.AREA_CODES.items()))
def test_area_codes(area: str, code: str) -> None:
    assert ad.get_area_code(area) == code
    assert len(code) == 3


# Check that a corrected geographical label resolves to the expected code.
def test_corrected_area_code() -> None:
    assert ad.get_area_code("C te d'Ivoire") == "CIV"


# Check the mapping result for an unknown geographical label.
def test_unknown_area_code() -> None:
    assert ad.get_area_code("Unknown Country") is None


# Compare audit counts with the changes made in the sample data.
def test_create_audit() -> None:
    original = create_china_data()
    analytical = ad.prepare_analysis_data(original)

    audit = ad.create_audit(original, analytical)
    values = audit.set_index("metric")["value"]

    assert values["original_records"] == 5
    assert values["original_geographical_areas"] == 5
    assert values["china_aggregate_records_excluded"] == 1
    assert values["analytical_records"] == 4
    assert values["analytical_geographical_areas"] == 4
    assert values["analytical_columns"] == 7
    assert values["missing_values"] == 0
    assert values["duplicate_records"] == 0
    assert values["remaining_china_aggregate_records"] == 0


# Check that geographical spelling corrections are counted.
def test_audit_spelling_correction() -> None:
    original = create_sample_data()
    original.loc[0, "area"] = "C te d'Ivoire"

    analytical = ad.prepare_analysis_data(original)
    audit = ad.create_audit(original, analytical)
    values = audit.set_index("metric")["value"]

    assert values["geographical_names_corrected"] == 1


# Confirm the audit records retained zero-production observations.
def test_audit_zero_production() -> None:
    data = create_sample_data()
    data.loc[0, "production"] = 0.0
    data.loc[0, "productivity_ratio"] = 0.0

    analytical = ad.prepare_analysis_data(data)
    audit = ad.create_audit(data, analytical)
    values = audit.set_index("metric")["value"]

    assert values["zero_production_records"] == 1


# Redirect the output paths and check the generated analytical CSV and audit.
def test_save_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Patch the output locations so the test never replaces the real analytical files.
    analysis_file = tmp_path / "analytical_crop_data.csv"
    audit_file = tmp_path / "analytical_data_audit.csv"

    monkeypatch.setattr(ad, "OUTPUT_FOLDER", tmp_path)
    monkeypatch.setattr(ad, "ANALYSIS_FILE", analysis_file)
    monkeypatch.setattr(ad, "AUDIT_FILE", audit_file)

    original = create_china_data()
    analytical = ad.prepare_analysis_data(original)
    audit = ad.create_audit(original, analytical)

    ad.save_outputs(analytical, audit)

    assert analysis_file.is_file()
    assert audit_file.is_file()

    pd.testing.assert_frame_equal(pd.read_csv(analysis_file), analytical)

    pd.testing.assert_frame_equal(pd.read_csv(audit_file), audit)


# Capture terminal output and check that the audit summary contains expected
# information.
def test_show_summary(capsys: pytest.CaptureFixture[str]) -> None:
    original = create_china_data()
    analytical = ad.prepare_analysis_data(original)
    audit = ad.create_audit(original, analytical)

    ad.show_summary(audit)

    output = capsys.readouterr().out

    assert "ALL ANALYTICAL DATA CHECKS PASSED" in output


# Run the analytical preparation entry point against temporary test files.
def test_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_file = tmp_path / "cleaned_crop_data.csv"
    analysis_file = tmp_path / "analytical_crop_data.csv"
    audit_file = tmp_path / "analytical_data_audit.csv"

    original = create_china_data()
    original.to_csv(input_file, index=False)

    monkeypatch.setattr(ad, "OUTPUT_FOLDER", tmp_path)
    monkeypatch.setattr(ad, "ANALYSIS_FILE", analysis_file)
    monkeypatch.setattr(ad, "AUDIT_FILE", audit_file)

    # Read the input CSV for tests that need the actual source data.
    def load_test_data() -> pd.DataFrame:
        return pd.read_csv(input_file)

    monkeypatch.setattr(ad, "load_cleaned_data", load_test_data)

    ad.main()

    assert analysis_file.is_file()
    assert audit_file.is_file()
    assert len(pd.read_csv(analysis_file)) == 4

    pd.testing.assert_frame_equal(pd.read_csv(input_file), original)


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    result = pytest.main([str(Path(__file__).resolve()), "-v"])

    raise SystemExit(result)


if __name__ == "__main__":
    main()
