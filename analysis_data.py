"""Prepare consistent analytical data for the crop production project."""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"

INPUT_FILE = OUTPUT_FOLDER / "cleaned_crop_data.csv"
ANALYSIS_FILE = OUTPUT_FOLDER / "analytical_crop_data.csv"
AUDIT_FILE = OUTPUT_FOLDER / "analytical_data_audit.csv"

KEY_COLUMNS = ["area", "item", "year"]

NUMERIC_COLUMNS = ["area_harvested", "yield", "production", "productivity_ratio"]

REQUIRED_COLUMNS = KEY_COLUMNS + NUMERIC_COLUMNS

AREA_CORRECTIONS = {
    "C te d'Ivoire": "Côte d'Ivoire",
    "C\ufffdte d'Ivoire": "Côte d'Ivoire",
    "T\ufffdrkiye": "Türkiye",
}

AREA_CODES = {
    "Bolivia (Plurinational State of)": "BOL",
    "Brunei Darussalam": "BRN",
    "China": "CHN",
    "China, mainland": "CHN",
    "China, Hong Kong SAR": "HKG",
    "China, Macao SAR": "MAC",
    "China, Taiwan Province of": "TWN",
    "Côte d'Ivoire": "CIV",
    "Democratic People's Republic of Korea": "PRK",
    "Democratic Republic of the Congo": "COD",
    "Iran (Islamic Republic of)": "IRN",
    "Lao People's Democratic Republic": "LAO",
    "Micronesia (Federated States of)": "FSM",
    "Netherlands (Kingdom of the)": "NLD",
    "Palestine": "PSE",
    "Republic of Korea": "KOR",
    "Republic of Moldova": "MDA",
    "Russian Federation": "RUS",
    "Syrian Arab Republic": "SYR",
    "Türkiye": "TUR",
    "United Kingdom of Great Britain and Northern Ireland": "GBR",
    "United Republic of Tanzania": "TZA",
    "United States of America": "USA",
    "Venezuela (Bolivarian Republic of)": "VEN",
    "Viet Nam": "VNM",
}


# Load the cleaned CSV, checking that the file exists first.
def load_cleaned_data(file_path: Path = INPUT_FILE) -> pd.DataFrame:
    if not file_path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {file_path}")

    return pd.read_csv(file_path, encoding="utf-8")


# Check the cleaned data before making a separate analytical copy.
def validate_data(data: pd.DataFrame) -> None:
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if data.empty:
        raise ValueError("Dataset is empty.")

    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    for column in ["area", "item"]:
        if data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Blank values found in {column}.")

    if data.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate crop-year-area records found.")

    numeric_data = data[["year"] + NUMERIC_COLUMNS]

    if not np.isfinite(numeric_data.to_numpy()).all():
        raise ValueError("Invalid numeric values found.")

    if not data["year"].mod(1).eq(0).all():
        raise ValueError("Invalid year values found.")

    if data["year"].le(0).any():
        raise ValueError("Nonpositive year values found.")

    if data["area_harvested"].le(0).any():
        raise ValueError("Invalid harvested area found.")

    if data[NUMERIC_COLUMNS].lt(0).any().any():
        raise ValueError("Negative measurement values found.")

    expected_ratio = data["production"] / data["area_harvested"]

    if not np.allclose(data["productivity_ratio"], expected_ratio):
        raise ValueError("Invalid productivity ratios found.")


# Standardize known geographical labels without modifying the source DataFrame.
def correct_area_names(data: pd.DataFrame) -> pd.DataFrame:
    # Correct only known source-label problems. Unknown replacement characters must be
    # reviewed rather than guessed.
    result = data.copy()

    result["area"] = result["area"].str.strip().replace(AREA_CORRECTIONS)

    if result["area"].str.contains("\ufffd", regex=False).any():
        raise ValueError("Unresolved geographical encoding errors found.")

    return result


# Check that the China aggregate overlaps its component areas before excluding it.
def verify_china_overlap(data: pd.DataFrame) -> int:
    # The overall China entry may include its component areas. Verify the overlap
    # before excluding the aggregate.
    aggregate = data[data["area"].eq("China")]

    if aggregate.empty:
        return 0

    component_names = [
        "China, mainland",
        "China, Hong Kong SAR",
        "China, Macao SAR",
        "China, Taiwan Province of",
    ]

    components = data[data["area"].isin(component_names)]

    aggregate_totals = aggregate.groupby(["item", "year"])["production"].sum()

    component_totals = components.groupby(["item", "year"])["production"].sum()

    comparison = pd.concat(
        [aggregate_totals.rename("aggregate"), component_totals.rename("components")],
        axis=1,
    )

    comparison = comparison.reindex(aggregate_totals.index)

    if comparison.isna().any().any():
        raise ValueError("Some China aggregate records have no component match.")

    difference = (comparison["aggregate"] - comparison["components"]).abs()

    tolerance = comparison["aggregate"].abs() * 0.01

    if not difference.le(tolerance).all():
        raise ValueError("China production overlap exceeds the 1% tolerance.")

    return len(aggregate)


# Exclude the verified overlapping China rows to avoid double-counting production.
def remove_aggregate_areas(data: pd.DataFrame) -> pd.DataFrame:
    verify_china_overlap(data)

    return data.loc[~data["area"].eq("China")].copy().reset_index(drop=True)


# Validate, standardize and remove overlapping aggregate rows for analysis.
def prepare_analysis_data(data: pd.DataFrame) -> pd.DataFrame:
    validate_data(data)

    result = correct_area_names(data)
    result = remove_aggregate_areas(result)

    validate_data(result)

    return result


# Read the cleaned data and apply the analytical preparation steps.
def load_analysis_data(file_path: Path = INPUT_FILE) -> pd.DataFrame:
    data = load_cleaned_data(file_path)

    return prepare_analysis_data(data)


# Look up the corrected geographical name in the area-code mapping.
def get_area_code(area: str) -> str | None:
    corrected_name = AREA_CORRECTIONS.get(area, area)

    return AREA_CODES.get(corrected_name)


# Record changes made between the cleaned and final analytical datasets.
def create_audit(original: pd.DataFrame, analytical: pd.DataFrame) -> pd.DataFrame:
    # Record the changes separately so the cleaned and analytical versions can be
    # traced.
    corrected_names = correct_area_names(original)

    spelling_changes = int(original["area"].ne(corrected_names["area"]).sum())

    china_records = int(original["area"].eq("China").sum())

    records = [
        ("original_records", len(original)),
        ("original_geographical_areas", original["area"].nunique()),
        ("china_aggregate_records_excluded", china_records),
        ("geographical_names_corrected", spelling_changes),
        ("analytical_records", len(analytical)),
        ("analytical_geographical_areas", analytical["area"].nunique()),
        ("analytical_columns", len(analytical.columns)),
        ("missing_values", int(analytical.isna().sum().sum())),
        ("duplicate_records", int(analytical.duplicated(KEY_COLUMNS).sum())),
        (
            "remaining_china_aggregate_records",
            int(analytical["area"].eq("China").sum()),
        ),
        ("zero_production_records", int(analytical["production"].eq(0).sum())),
    ]

    return pd.DataFrame(records, columns=["metric", "value"])


# Write the analytical dataset and audit table as separate CSV files.
def save_outputs(data: pd.DataFrame, audit: pd.DataFrame) -> None:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    data.to_csv(ANALYSIS_FILE, index=False, encoding="utf-8")

    audit.to_csv(AUDIT_FILE, index=False, encoding="utf-8")


# Print the analytical preparation audit for inspection.
def show_summary(audit: pd.DataFrame) -> None:
    print("\nANALYTICAL DATA PREPARATION")
    print("=" * 60)

    print(audit.to_string(index=False))

    print("\nGenerated files:")
    print(ANALYSIS_FILE)
    print(AUDIT_FILE)

    print("\nOriginal cleaned dataset preserved.")
    print("Existing MySQL database unchanged.")
    print("ALL ANALYTICAL DATA CHECKS PASSED")


# Prepare the analytical copy and write its audit without changing the cleaned source.
def main() -> None:
    original = load_cleaned_data()

    analytical = prepare_analysis_data(original)

    audit = create_audit(original, analytical)

    save_outputs(analytical, audit)

    show_summary(audit)


if __name__ == "__main__":
    main()
