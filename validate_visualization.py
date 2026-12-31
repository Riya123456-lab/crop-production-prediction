"""Automated validation of the crop visualization module."""

import hashlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_FOLDER = BASE_DIR / "outputs"
VISUAL_FOLDER = OUTPUT_FOLDER / "visualizations"
CODE_FOLDER = BASE_DIR / "Data Visualization"

INPUT_FILE = OUTPUT_FOLDER / "analytical_crop_data.csv"
REPORT_FILE = OUTPUT_FOLDER / "visualization_validation_report.txt"

MAIN_FILE = CODE_FOLDER / "data_visualization.py"
DRY_RUN_FILE = CODE_FOLDER / "data_visualization_dry_run.py"
TEST_FILE = CODE_FOLDER / "data_visualization_unittest.py"

PYTHON_FILES = [str(MAIN_FILE), str(DRY_RUN_FILE), str(TEST_FILE)]

EXPECTED_PNG = [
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
]

EXPECTED_HTML = ["world_production_map.html", "world_weighted_yield_map.html"]

AUDIT_FILE = VISUAL_FOLDER / "geographical_mapping_audit.csv"


# Print the message and keep the same text for the final report.
def show_message(message: str, messages: list[str]) -> None:
    print(message)
    messages.append(message)


# Stop when a required check fails.
def check_result(condition: bool, name: str, messages: list[str]) -> None:
    if not condition:
        show_message(f"FAIL: {name}", messages)
        raise RuntimeError(name)

    show_message(f"PASS: {name}", messages)


# Calculate a checksum to verify that protected source data stays unchanged.
def get_file_hash(file_path: Path) -> str:
    return hashlib.sha256(file_path.read_bytes()).hexdigest()


# Prepare the child process environment for consistent validation output.
def get_environment() -> dict[str, str]:
    environment = os.environ.copy()
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["MPLBACKEND"] = "Agg"

    return environment


# Record the outcome of each validation check.
def run_check(name: str, arguments: list[str], messages: list[str]) -> None:
    show_message(f"\n{name}", messages)
    show_message("-" * 60, messages)

    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=get_environment(),
        check=False,
    )

    if result.stdout:
        show_message(result.stdout.strip(), messages)

    if result.stderr:
        show_message(result.stderr.strip(), messages)

    check_result(result.returncode == 0, name, messages)


# Check that every required file exists and is not empty.
def verify_files(files: list[Path], messages: list[str]) -> None:
    for file_path in files:
        check_result(file_path.is_file(), f"File exists: {file_path.name}", messages)

        check_result(
            file_path.stat().st_size > 0,
            f"File is not empty: {file_path.name}",
            messages,
        )


# Check the analytical dataset used to generate the charts.
def verify_input(messages: list[str]) -> None:
    data = pd.read_csv(INPUT_FILE)

    check_result(len(data) == 44242, "44,242 analytical records", messages)

    check_result(data["area"].nunique() == 199, "199 geographical areas", messages)

    check_result(not bool(data.isna().any().any()), "No missing values", messages)

    check_result(
        not bool(data.duplicated(["area", "item", "year"]).any()),
        "No duplicate crop-year-area records",
        messages,
    )

    check_result(
        not bool(data["area"].eq("China").any()),
        "No overlapping China aggregate records",
        messages,
    )


# Compare the number of PNG and HTML files against the expected outputs.
def verify_output_counts(messages: list[str]) -> None:
    png_files = list(VISUAL_FOLDER.glob("*.png"))
    html_files = list(VISUAL_FOLDER.glob("*.html"))
    csv_files = list(VISUAL_FOLDER.glob("*.csv"))

    check_result(len(png_files) == 18, "18 PNG charts generated", messages)

    check_result(len(html_files) == 2, "2 HTML maps generated", messages)

    check_result(
        len(csv_files) == 1, "1 geographical mapping audit generated", messages
    )

    check_result(
        {path.name for path in png_files} == set(EXPECTED_PNG),
        "All expected PNG filenames",
        messages,
    )

    check_result(
        {path.name for path in html_files} == set(EXPECTED_HTML),
        "All expected HTML filenames",
        messages,
    )

    check_result(
        csv_files[0].name == AUDIT_FILE.name, "Correct mapping audit filename", messages
    )


# Open the required PNGs and check their image properties.
def verify_png_charts(messages: list[str]) -> None:
    # Inspect the actual image files as well as checking that their paths exist.
    for name in EXPECTED_PNG:
        file_path = VISUAL_FOLDER / name

        verify_files([file_path], messages)

        with Image.open(file_path) as image:
            check_result(image.format == "PNG", f"Valid PNG format: {name}", messages)

            check_result(
                image.width > 0 and image.height > 0,
                f"Valid image dimensions: {name}",
                messages,
            )

            dpi = image.info.get("dpi", (0, 0))

            check_result(
                all(abs(value - 300) < 1 for value in dpi),
                f"300 DPI resolution: {name}",
                messages,
            )

            image.verify()

        with Image.open(file_path) as image:
            image.load()

        show_message(f"PASS: Image integrity: {name}", messages)


# Inspect the exported HTML maps and check their mapping codes.
def verify_html_maps(messages: list[str]) -> None:
    # Validate the exported HTML artifacts; browser rendering is a separate check.
    audit = pd.read_csv(AUDIT_FILE)
    codes = audit["iso_code"].dropna().astype(str).tolist()

    for name in EXPECTED_HTML:
        file_path = VISUAL_FOLDER / name

        verify_files([file_path], messages)

        html = file_path.read_text(encoding="utf-8")

        check_result(
            "Plotly.newPlot" in html, f"Plotly content exists: {name}", messages
        )

        check_result(
            "choropleth" in html, f"Choropleth content exists: {name}", messages
        )

        check_result(
            all(f'"{code}"' in html for code in codes),
            f"All expected ISO codes present: {name}",
            messages,
        )


# Compare the geographical audit against the source data and expected mappings.
def verify_mapping_audit(messages: list[str]) -> None:
    # Distinguish a resolved geographical code from a visual confirmation that the map
    # rendered.
    audit = pd.read_csv(AUDIT_FILE)
    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "area",
        "iso_code",
        "production",
        "area_harvested",
        "weighted_yield",
        "mapping_status",
    ]

    check_result(
        all(column in audit.columns for column in required_columns),
        "Required mapping audit columns",
        messages,
    )

    check_result(len(audit) == 199, "199 geographical mapping records", messages)

    check_result(
        bool(audit["iso_code"].notna().all()), "All ISO codes resolved", messages
    )

    check_result(bool(audit["iso_code"].is_unique), "No duplicate ISO codes", messages)

    check_result(
        bool(audit["area"].is_unique), "No duplicate geographical areas", messages
    )

    check_result(
        set(audit["area"]) == set(data["area"]),
        "Complete geographical area coverage",
        messages,
    )

    check_result(
        bool(audit["iso_code"].str.fullmatch("[A-Z]{3}").all()),
        "Valid ISO code format",
        messages,
    )

    expected = data.groupby("area")[["production", "area_harvested"]].sum().sort_index()

    actual = audit.set_index("area").sort_index()

    check_result(
        bool(np.allclose(actual["production"], expected["production"])),
        "Production totals correct for every area",
        messages,
    )

    check_result(
        bool(np.allclose(actual["area_harvested"], expected["area_harvested"])),
        "Harvested area totals correct for every area",
        messages,
    )

    expected_yield = expected["production"] * 1000 / expected["area_harvested"]

    check_result(
        bool(np.allclose(actual["weighted_yield"], expected_yield)),
        "Weighted yield correct for every area",
        messages,
    )


# Write the accumulated verification messages to a report file.
def save_report(messages: list[str]) -> None:
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    REPORT_FILE.write_text("\n".join(messages) + "\n", encoding="utf-8")

    print(f"\nValidation report: {REPORT_FILE}")


# Run the visualization validation steps and save the chart and mapping audit results.
def main() -> None:
    messages: list[str] = []
    success = False
    original_hash: str | None = None

    show_message("=" * 60, messages)
    show_message("DATA VISUALIZATION VALIDATION", messages)
    show_message("=" * 60, messages)

    show_message(f"Started: {datetime.now():%Y-%m-%d %H:%M:%S}", messages)

    try:
        show_message("\n1. REQUIRED FILE VERIFICATION", messages)

        verify_files([INPUT_FILE, MAIN_FILE, DRY_RUN_FILE, TEST_FILE], messages)

        original_hash = get_file_hash(INPUT_FILE)

        show_message("\n2. ANALYTICAL DATA VERIFICATION", messages)

        verify_input(messages)

        run_check(
            "3. PYTHON SYNTAX VALIDATION", ["-m", "py_compile", *PYTHON_FILES], messages
        )

        run_check("4. BLACK FORMATTING", ["-m", "black", *PYTHON_FILES], messages)

        run_check("5. MYPY VALIDATION", ["-m", "mypy", *PYTHON_FILES], messages)

        run_check(
            "6. FLAKE8 VALIDATION",
            [
                "-m",
                "flake8",
                *PYTHON_FILES,
                "--max-line-length=88",
                "--extend-ignore=E203",
            ],
            messages,
        )

        run_check(
            "7. UNIT AND EDGE-CASE TESTING",
            ["-m", "pytest", str(TEST_FILE), "-v"],
            messages,
        )

        run_check("8. DRY-RUN TESTING", [str(DRY_RUN_FILE)], messages)

        run_check("9. ACTUAL VISUALIZATION EXECUTION", [str(MAIN_FILE)], messages)

        show_message("\n10. OUTPUT FILE VERIFICATION", messages)

        verify_output_counts(messages)

        show_message("\n11. PNG IMAGE INTEGRITY", messages)

        verify_png_charts(messages)

        show_message("\n12. GEOGRAPHICAL MAPPING AUDIT", messages)

        verify_mapping_audit(messages)

        show_message("\n13. INTERACTIVE HTML MAP VERIFICATION", messages)

        verify_html_maps(messages)

        success = True

    except Exception as error:
        show_message(f"\nValidation error: {error}", messages)

    finally:
        show_message("\n14. ANALYTICAL DATA PRESERVATION", messages)

        if original_hash is not None:
            try:
                check_result(
                    original_hash == get_file_hash(INPUT_FILE),
                    "Original analytical dataset unchanged",
                    messages,
                )
            except Exception as error:
                success = False
                show_message(str(error), messages)
        else:
            success = False
            show_message("Dataset preservation not verified", messages)

        show_message("\n" + "=" * 60, messages)

        if success:
            show_message("ALL DATA VISUALIZATION VALIDATION CHECKS PASSED", messages)
        else:
            show_message("DATA VISUALIZATION VALIDATION FAILED", messages)

        show_message("=" * 60, messages)

        show_message(f"Completed: {datetime.now():%Y-%m-%d %H:%M:%S}", messages)

        save_report(messages)

    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
