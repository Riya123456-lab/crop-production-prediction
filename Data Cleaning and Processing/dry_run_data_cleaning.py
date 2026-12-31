"""
dry_run_data_cleaning.py

Simple dry run for the crop production data cleaning code.
This file uses small dummy data instead of the real dataset.
"""

import pandas as pd


def create_dummy_data():
    """Create simple crop data for testing."""

    # Use two crops with known area, yield and production values for a quick hand
    # calculation.
    dummy_data = pd.DataFrame(
        {
            "area": [
                "Testland",
                "Testland",
                "Testland",
                "Testland",
                "Testland",
                "Testland",
            ],
            "item": ["Wheat", "Wheat", "Wheat", "Rice", "Rice", "Rice"],
            "element": [
                "Area harvested",
                "Yield",
                "Production",
                "Area harvested",
                "Yield",
                "Production",
            ],
            "year": [2020, 2020, 2020, 2021, 2021, 2021],
            "unit": ["ha", "kg/ha", "t", "ha", "kg/ha", "t"],
            "value": [10, 2000, 20, 5, 3000, 15],
        }
    )

    return dummy_data


# Standardize headers before using them in the cleaning steps.
def clean_column_names(data):
    """Make column names simple and consistent."""

    cleaned_data = data.copy()

    cleaned_data.columns = (
        cleaned_data.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )

    return cleaned_data


# Turn numeric-looking text into numbers before doing calculations.
def convert_to_numeric(data, numeric_columns):
    """Convert selected columns into numeric values."""

    cleaned_data = data.copy()

    for column in numeric_columns:
        cleaned_data[column] = pd.to_numeric(cleaned_data[column], errors="coerce")

    cleaned_data = cleaned_data.dropna(subset=numeric_columns).copy()

    return cleaned_data


# Keep the three crop measurements expected by the reshape step.
def filter_required_elements(data):
    """Keep Area harvested, Yield, and Production rows."""

    required_elements = ["Area harvested", "Yield", "Production"]

    filtered_data = data[data["element"].isin(required_elements)].copy()

    return filtered_data


# Turn the sample measurement rows into harvested area, yield and production columns.
def pivot_crop_data(data):
    """Convert element values into separate columns."""

    # The toy input stores measurements in rows. Each crop-year pair becomes one
    # output record.
    pivoted_data = data.pivot_table(
        index=["area", "item", "year"], columns="element", values="value", aggfunc="sum"
    ).reset_index()

    pivoted_data.columns.name = None

    return pivoted_data


# Keep only rows with positive values in the columns being checked.
def keep_positive_rows(data, columns_to_check):
    """Keep rows where selected values are greater than zero."""

    cleaned_data = data.copy()

    for column in columns_to_check:
        cleaned_data = cleaned_data[cleaned_data[column] > 0]

    return cleaned_data.copy()


# Calculate production per harvested hectare in the sample dataset.
def create_productivity_ratio(data):
    """Calculate production divided by area harvested."""

    # The sample production is in tonnes; dividing by hectares should return tonnes
    # per hectare.
    result_data = data.copy()

    result_data["productivity_ratio"] = (
        result_data["production"] / result_data["area_harvested"]
    )

    return result_data


# Compare the dry-run data with the expected records and calculations.
def check_results(data):
    """Compare actual results with expected values."""

    # Read each crop separately so a correct overall total cannot hide an incorrect
    # individual row.
    wheat_data = data[data["item"] == "Wheat"].iloc[0]

    rice_data = data[data["item"] == "Rice"].iloc[0]

    print("\nCHECKING EXPECTED RESULTS")
    print("-" * 40)

    # Wheat should have production 20.
    assert wheat_data["production"] == 20

    # Wheat should have harvested area 10.
    assert wheat_data["area_harvested"] == 10

    # Wheat productivity should be 20 / 10 = 2.
    assert wheat_data["productivity_ratio"] == 2.0

    # Rice should have production 15.
    assert rice_data["production"] == 15

    # Rice should have harvested area 5.
    assert rice_data["area_harvested"] == 5

    # Rice productivity should be 15 / 5 = 3.
    assert rice_data["productivity_ratio"] == 3.0

    print("Wheat production: PASS")
    print("Wheat area harvested: PASS")
    print("Wheat productivity ratio: PASS")

    print("Rice production: PASS")
    print("Rice area harvested: PASS")
    print("Rice productivity ratio: PASS")

    print("\nALL DRY-RUN TESTS PASSED")


# Start the controlled dry run when this script is executed directly.
def main():
    """Run the data cleaning dry run."""

    # This small demonstration prints intermediate tables. The production pipeline is
    # tested separately in data_cleaning_unittest.py.
    print("\nSTEP 1 - ORIGINAL DUMMY DATA")
    print("-" * 40)

    crop_data = create_dummy_data()

    print(crop_data)

    print("\nSTEP 2 - CLEAN COLUMN NAMES")
    print("-" * 40)

    crop_data = clean_column_names(crop_data)

    print(crop_data.columns.tolist())

    print("\nSTEP 3 - CONVERT NUMERIC COLUMNS")
    print("-" * 40)

    crop_data = convert_to_numeric(crop_data, ["year", "value"])

    print(crop_data)

    print("\nSTEP 4 - FILTER REQUIRED ELEMENTS")
    print("-" * 40)

    crop_data = filter_required_elements(crop_data)

    print(crop_data)

    print("\nSTEP 5 - PIVOT DATA")
    print("-" * 40)

    crop_data = pivot_crop_data(crop_data)

    print(crop_data)

    print("\nSTEP 6 - CLEAN PIVOTED COLUMN NAMES")
    print("-" * 40)

    crop_data = clean_column_names(crop_data)

    print(crop_data)

    print("\nSTEP 7 - KEEP POSITIVE VALUES")
    print("-" * 40)

    crop_data = keep_positive_rows(crop_data, ["area_harvested", "yield", "production"])

    print(crop_data)

    print("\nSTEP 8 - CREATE PRODUCTIVITY RATIO")
    print("-" * 40)

    crop_data = create_productivity_ratio(crop_data)

    print(crop_data)

    print("\nEXPECTED FINAL RESULT")
    print("-" * 40)

    print("""
Rice:
Area Harvested = 5
Yield = 3000
Production = 15
Productivity Ratio = 15 / 5 = 3.0

Wheat:
Area Harvested = 10
Yield = 2000
Production = 20
Productivity Ratio = 20 / 10 = 2.0
""")

    # Check whether the actual values match our expected values.
    check_results(crop_data)


# Start the dry-run program.
if __name__ == "__main__":
    main()
