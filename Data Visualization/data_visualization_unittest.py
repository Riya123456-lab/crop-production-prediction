"""Unit and integration tests for crop production visualizations."""

from pathlib import Path
from typing import Literal

import pandas as pd
import pytest
from PIL import Image

import data_visualization as viz
from data_visualization_dry_run import create_dummy_data


# Give the visualization tests a fresh copy of the sample crop records.
@pytest.fixture
def data() -> pd.DataFrame:
    return create_dummy_data()


# Check grouped totals and their requested ranking order.
@pytest.mark.parametrize("ascending, expected", [(False, "Wheat"), (True, "Rice")])
def test_group_total(data: pd.DataFrame, ascending: bool, expected: str) -> None:
    result = viz.get_group_summary(data, "item", "production", 1, ascending)

    assert len(result) == 1
    assert result.iloc[0]["item"] == expected
    assert result.iloc[0]["production"] == (90 if expected == "Wheat" else 60)


# Compare the grouped mean with the manually expected result.
def test_average(data: pd.DataFrame) -> None:
    result = viz.get_average_summary(data, "item", "yield").set_index("item")

    assert result.loc["Wheat", "yield"] == 300
    assert result.loc["Rice", "yield"] == 300


# Check each supported yearly aggregation against known values.
@pytest.mark.parametrize(
    "aggregation, expected",
    [("sum", [30, 120]), ("mean", [15, 40]), ("min", [10, 30]), ("max", [20, 50])],
)
def test_yearly(
    data: pd.DataFrame,
    aggregation: Literal["sum", "mean", "min", "max"],
    expected: list[int],
) -> None:
    result = viz.get_yearly_summary(data, "production", aggregation=aggregation)

    assert result["year"].tolist() == [2020, 2021]
    assert result["production"].tolist() == expected


# Verify the occurrence counts from the sample crop labels.
def test_counts(data: pd.DataFrame) -> None:
    result = viz.get_count_summary(data, "item")

    assert result.set_index("item")["record_count"].to_dict() == {"Wheat": 3, "Rice": 2}


# Check weighted yield against a calculation based on total production and area.
def test_weighted_yield(data: pd.DataFrame) -> None:
    # Changing one production value makes the weighted result distinguishable from a
    # simple mean.
    data.loc[0, "production"] = 20.0

    result = viz.get_weighted_yield(data, "item").set_index("item")

    assert result.loc["Wheat", "weighted_yield"] == pytest.approx(100000 / 90)
    assert result.loc["Rice", "weighted_yield"] == 1000


# Check the growth result against the sample's known endpoint or annual values.
def test_growth(data: pd.DataFrame) -> None:
    result = viz.get_growth(data)

    assert pd.isna(result.iloc[0]["growth"])
    assert result.iloc[1]["growth"] == pytest.approx(300)


# Check that a missing or zero baseline does not create a misleading growth value.
@pytest.mark.parametrize("case", ["gap", "zero"])
def test_undefined_growth(data: pd.DataFrame, case: str) -> None:
    # A missing intervening year or a zero comparison total makes annual percentage
    # growth undefined.
    if case == "gap":
        data.loc[data.year.eq(2021), "year"] = 2022
    else:
        data.loc[data.year.eq(2020), "production"] = 0.0

    assert viz.get_growth(data)["growth"].isna().all()


# Check the geographical code lookup against the expected code.
@pytest.mark.parametrize(
    "area, code",
    [
        ("India", "IND"),
        ("Malaysia", "MYS"),
        ("Australia", "AUS"),
        ("China, mainland", "CHN"),
        ("China, Hong Kong SAR", "HKG"),
        ("China, Macao SAR", "MAC"),
        ("China, Taiwan Province of", "TWN"),
        ("Türkiye", "TUR"),
        ("Côte d'Ivoire", "CIV"),
        ("United States of America", "USA"),
        ("Unknown test area", None),
    ],
)
def test_area_codes(area: str, code: str | None) -> None:
    assert viz.resolve_area_code(area) == code


# Exercise the file-loading and output-saving helpers using temporary files.
def test_io(data: pd.DataFrame, tmp_path: Path) -> None:
    folder = tmp_path / "nested" / "charts"

    viz.create_output_folder(folder)
    viz.create_output_folder(folder)

    path = folder / "data.csv"

    data.to_csv(path, index=False)

    pd.testing.assert_frame_equal(viz.load_cleaned_data(path), data)


# A missing input file should raise the expected error.
def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        viz.load_cleaned_data(tmp_path / "missing.csv")


# Make sure invalid inputs are rejected rather than producing misleading results.
@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "missing_column",
        "duplicate",
        "missing_value",
        "negative",
        "zero_area",
        "ratio",
        "china",
        "infinite",
        "fractional_year",
        "blank",
        "top_n",
    ],
)
def test_invalid_input(data: pd.DataFrame, tmp_path: Path, case: str) -> None:
    top_n = 10

    if case == "empty":
        data = data.iloc[:0]

    elif case == "missing_column":
        data = data.drop(columns=["yield"])

    elif case == "duplicate":
        data = pd.concat([data, data.iloc[:1]], ignore_index=True)

    elif case == "missing_value":
        data.loc[0, "yield"] = float("nan")

    elif case == "negative":
        data.loc[0, "production"] = -1.0

    elif case == "zero_area":
        data.loc[0, "area_harvested"] = 0.0

    elif case == "ratio":
        data.loc[0, "productivity_ratio"] = 99.0

    elif case == "china":
        data.loc[0, "area"] = "China"

    elif case == "infinite":
        data.loc[0, "yield"] = float("inf")

    elif case == "fractional_year":
        data["year"] = data["year"].astype(float)
        data.loc[0, "year"] = 2020.5

    elif case == "blank":
        data.loc[0, "item"] = " "

    else:
        top_n = 0

    with pytest.raises(ValueError):
        viz.run_all_visualizations(data, tmp_path, top_n)

    assert not list(tmp_path.iterdir())


# Check that the complete expected output set is created.
def test_all_outputs(data: pd.DataFrame, tmp_path: Path) -> None:
    # Save the charts in a temporary folder and retain the original sample for an
    # input-mutation check.
    original = data.copy(deep=True)

    viz.run_all_visualizations(data, tmp_path)

    pngs = list(tmp_path.glob("*.png"))
    maps = list(tmp_path.glob("*.html"))
    csv_files = list(tmp_path.glob("*.csv"))

    # Verify the expected number of output files.
    assert len(pngs) == 20
    assert len(maps) == 2
    assert len(csv_files) == 1

    # Verify the additional outlier charts.
    expected_charts = [
        "yield_outliers_boxplot.png",
        "area_harvested_outliers_boxplot.png",
    ]

    for file_name in expected_charts:
        chart_path = tmp_path / file_name

        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0

    # Verify the integrity of all PNG charts.
    for path in pngs:
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert image.width > 0
            assert image.height > 0

            image.verify()

    # Verify both geographical maps.
    for path in maps:
        html = path.read_text(encoding="utf-8")

        assert "Plotly.newPlot" in html

        for code in ["IND", "MYS", "AUS"]:
            assert code in html

    # Verify the geographical mapping audit.
    audit_path = tmp_path / "geographical_mapping_audit.csv"

    assert audit_path.is_file()
    assert audit_path.stat().st_size > 0

    audit = pd.read_csv(audit_path)

    assert set(audit["iso_code"]) == {"IND", "MYS", "AUS"}

    assert audit["iso_code"].is_unique
    assert audit["production"].sum() == pytest.approx(150)

    # Verify that source data remains unchanged.
    pd.testing.assert_frame_equal(data, original)


# Verify that unresolved geographical names appear in the mapping audit.
def test_unmapped_areas(data: pd.DataFrame, tmp_path: Path) -> None:
    # Unknown place names should be reported rather than silently assigned a made-up
    # country code.
    data["area"] = "Unknown test area"

    with pytest.raises(ValueError, match="No geographical codes resolved"):
        viz.create_maps(data, tmp_path)

    audit = pd.read_csv(tmp_path / "geographical_mapping_audit.csv")

    assert audit["iso_code"].isna().all()


# Run this module's tests directly and return pytest's exit status.
def main() -> None:
    raise SystemExit(pytest.main([__file__, "-v"]))


if __name__ == "__main__":
    main()
