"""Interactive dashboard for the Crop Production Project."""

from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn import __version__ as sklearn_version

# Keep important project paths in one place.
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FOLDER = BASE_DIR / "outputs"
DATA_FILE = OUTPUT_FOLDER / "analytical_crop_data.csv"
MODEL_FILE = OUTPUT_FOLDER / "models" / "random_forest_model.pkl"
SQL_FOLDER = BASE_DIR / "SQL"
VISUAL_FOLDER = OUTPUT_FOLDER / "visualizations"

FEATURES = ["area", "item", "year", "area_harvested", "yield"]
COLUMNS = FEATURES + ["production", "productivity_ratio"]
KEYS = ["area", "item", "year"]


# Read the dashboard's analytical CSV after checking that it exists.
def load_crop_data(file_path: Path) -> pd.DataFrame:
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    return pd.read_csv(file_path)


# Check the required fields, unique crop-year keys and numeric integrity.
def validate_crop_data(data: pd.DataFrame) -> None:
    if data.empty:
        raise ValueError("The dataset is empty.")

    if not set(COLUMNS).issubset(data.columns):
        raise ValueError("Required columns are missing.")

    if data[COLUMNS].isna().any().any():
        raise ValueError("Missing values detected.")

    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate records detected.")

    for column in ["area", "item"]:
        if data[column].astype(str).str.strip().eq("").any():
            raise ValueError("Blank area or crop detected.")

    numbers = data[COLUMNS[2:]].to_numpy(dtype=float)

    if not np.isfinite(numbers).all():
        raise ValueError("Invalid numeric values detected.")

    if data["area_harvested"].le(0).any():
        raise ValueError("Harvested area must be positive.")

    if data[["production", "yield"]].lt(0).any().any():
        raise ValueError("Negative measurements detected.")

    if data["year"].mod(1).ne(0).any():
        raise ValueError("Invalid year detected.")

    if data["area"].eq("China").any():
        raise ValueError("Overlapping China aggregate detected.")

    np.testing.assert_allclose(
        data["productivity_ratio"],
        data["production"] / data["area_harvested"],
        rtol=1e-8,
        atol=1e-8,
    )


# Read the analytical table using the supplied password and configured MySQL user.
def load_mysql_data(password: str) -> pd.DataFrame:
    import mysql.connector
    import os

    connection = mysql.connector.connect(
        host="localhost",
        port=3306,
        user=os.getenv("MYSQL_USER", "root"),
        password=password,
        database="crop_production_db",
        charset="utf8mb4",
        connection_timeout=10,
        use_pure=True,
    )

    try:
        cursor = connection.cursor()

        try:
            cursor.execute("""
                SELECT area, item, `year`, area_harvested,
                       `yield`, production, productivity_ratio
                FROM crop_production
                """)

            rows = cursor.fetchall()

            return pd.DataFrame(rows, columns=COLUMNS)

        finally:
            cursor.close()

    finally:
        connection.close()


# Validate and sort both sources before checking that the analytical records agree.
def verify_source_data(mysql_data: pd.DataFrame, csv_data: pd.DataFrame) -> None:
    validate_crop_data(mysql_data)
    validate_crop_data(csv_data)

    left = mysql_data[COLUMNS].sort_values(KEYS).reset_index(drop=True)
    right = csv_data[COLUMNS].sort_values(KEYS).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        left, right, check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-8
    )


# Apply the year, area and crop selections to a copy of the matching records.
def filter_crop_data(
    dataframe: pd.DataFrame,
    selected_areas: list[str],
    selected_items: list[str],
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    result = dataframe[dataframe["year"].between(start_year, end_year)].copy()

    if selected_areas:
        result = result[result["area"].isin(selected_areas)]

    if selected_items:
        result = result[result["item"].isin(selected_items)]

    return result


# Collect summary values used by the dashboard, including the unweighted mean yield.
def get_dashboard_metrics(dataframe: pd.DataFrame) -> dict[str, float | int]:
    return {
        "records": len(dataframe),
        "production": float(dataframe["production"].sum()),
        "yield": float(dataframe["yield"].mean()),
        "area_harvested": float(dataframe["area_harvested"].sum()),
    }


# Use total production and harvested area to obtain kg per hectare.
def calculate_weighted_yield(data: pd.DataFrame) -> float:
    area = float(data["area_harvested"].sum())

    if area <= 0:
        return 0.0

    return float(data["production"].sum()) * 1000 / area


# Sum production by year in chronological order for the trend chart.
def get_yearly_production(dataframe: pd.DataFrame) -> pd.DataFrame:
    return (
        dataframe.groupby("year")["production"].sum().reset_index().sort_values("year")
    )


# Rank crops by total production and keep the requested number of results.
def get_crop_production(dataframe: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    return (
        dataframe.groupby("item")["production"]
        .sum()
        .reset_index()
        .sort_values("production", ascending=False)
        .head(top_n)
    )


# Rank crops by arithmetic mean of the reported yield values.
def get_crop_yield(dataframe: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    return (
        dataframe.groupby("item")["yield"]
        .mean()
        .reset_index()
        .sort_values("yield", ascending=False)
        .head(top_n)
    )


# Summarize groups by total production and harvested area, then calculate weighted
# yield.
def get_group_summary(data: pd.DataFrame, group: str | list[str]) -> pd.DataFrame:
    result = data.groupby(group)[["production", "area_harvested"]].sum().reset_index()

    result["weighted_yield"] = result["production"] * 1000 / result["area_harvested"]

    return result.sort_values("production", ascending=False)


# Calculate growth only for consecutive years with a valid previous-year baseline.
def get_annual_growth(data: pd.DataFrame) -> pd.DataFrame:
    result = get_yearly_production(data)

    previous = result["production"].shift(1)
    consecutive = result["year"].diff().eq(1)

    result["growth"] = (
        (result["production"] - previous) / previous.where(previous.ne(0)) * 100
    ).where(consecutive)

    return result


# Calculate the correlation matrix for area, yield and production.
def get_correlations(data: pd.DataFrame) -> pd.DataFrame:
    return data[["area_harvested", "yield", "production"]].corr()


# Find unusual values using separate IQR bounds for each crop.
def get_outliers(data: pd.DataFrame, column: str) -> pd.DataFrame:
    # Apply the IQR limits within each crop instead of mixing crops with very
    # different production ranges.
    grouped = data.groupby("item")[column]

    q1 = grouped.transform("quantile", q=0.25)
    q3 = grouped.transform("quantile", q=0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    valid_group = grouped.transform("size").ge(4)

    mask = valid_group & (data[column].lt(lower) | data[column].gt(upper))

    return data.loc[mask].copy()


# Recalculate yield from area and production, then flag differences above the tolerance.
def get_yield_discrepancies(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()

    result["calculated_yield"] = result["production"] * 1000 / result["area_harvested"]

    difference = (result["yield"] - result["calculated_yield"]).abs()

    denominator = result["yield"].abs()

    result["difference_percent"] = (
        difference / denominator.where(denominator.ne(0)) * 100
    )

    mask = result["difference_percent"].gt(5) | (denominator.eq(0) & difference.gt(0))

    return result.loc[mask].copy()


# Validate area and yield before converting their product from kg to tonnes.
def calculate_formula_production(area_harvested: float, crop_yield: float) -> float:
    # Convert kilograms to tonnes after multiplying hectares by kilograms per hectare.
    if not np.isfinite([area_harvested, crop_yield]).all():
        raise ValueError("Inputs must be finite numbers.")

    if area_harvested <= 0 or crop_yield < 0:
        raise ValueError("Invalid harvested area or yield.")

    return area_harvested * crop_yield / 1000


# Load the version-compatible saved model and check the expected feature fields.
@st.cache_resource
def load_prediction_model(file_path: Path, modified_time: int) -> Any:
    if not file_path.is_file():
        raise FileNotFoundError(f"Model not found: {file_path}")

    if sklearn_version != "1.6.1":
        raise RuntimeError(
            "This saved model requires scikit-learn 1.6.1. "
            "Install requirements.txt in a fresh virtual environment."
        )
    model = joblib.load(file_path)

    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Unexpected model features.")

    return model


# Validate scenario inputs and use the fitted pipeline to estimate production.
def predict_production(
    model: Any,
    area: str,
    item: str,
    year: int,
    area_harvested: float,
    crop_yield: float,
) -> float:
    calculate_formula_production(area_harvested, crop_yield)

    if not area.strip() or not item.strip():
        raise ValueError("Area and crop must be supplied.")

    if not np.isfinite(year) or year % 1 != 0:
        raise ValueError("Year must be an integer.")

    inputs = pd.DataFrame(
        [[area, item, year, area_harvested, crop_yield]], columns=FEATURES
    )

    prediction = float(model.predict(inputs)[0])

    if not np.isfinite(prediction) or prediction < 0:
        raise ValueError("Invalid model prediction.")

    return prediction


# Clear selected areas and crops, and restore the full year range.
def reset_filters(minimum: int, maximum: int) -> None:
    st.session_state["filter_areas"] = []
    st.session_state["filter_items"] = []
    st.session_state["filter_years"] = (minimum, maximum)


# Create the sidebar controls and return the selections for filtering.
def show_sidebar_filters(
    dataframe: pd.DataFrame,
) -> tuple[list[str], list[str], int, int]:
    st.sidebar.header("Filters")

    areas = sorted(dataframe["area"].astype(str).unique().tolist())
    items = sorted(dataframe["item"].astype(str).unique().tolist())

    minimum = int(dataframe["year"].min())
    maximum = int(dataframe["year"].max())

    st.sidebar.button(
        "Reset all filters", on_click=reset_filters, args=(minimum, maximum)
    )

    if "filter_areas" not in st.session_state:
        st.session_state["filter_areas"] = []

    if "filter_items" not in st.session_state:
        st.session_state["filter_items"] = []

    if "filter_years" not in st.session_state:
        st.session_state["filter_years"] = (minimum, maximum)

    selected_areas = st.sidebar.multiselect("Select areas", areas, key="filter_areas")

    selected_items = st.sidebar.multiselect("Select crops", items, key="filter_items")

    if minimum == maximum:
        years = (minimum, maximum)
    else:
        years = cast(
            tuple[int, int],
            st.sidebar.slider(
                "Select year range",
                min_value=minimum,
                max_value=maximum,
                key="filter_years",
            ),
        )

    return selected_areas, selected_items, int(years[0]), int(years[1])


# Expose the current DataFrame as a CSV download without the index.
def show_download(data: pd.DataFrame, file_name: str) -> None:
    st.download_button(
        label=f"Download {file_name}",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=file_name,
        mime="text/csv",
        key=f"download_{file_name}",
        on_click="ignore",
    )


# Display the four overview indicators using the selected records.
def show_metrics(data: pd.DataFrame) -> None:
    metrics = get_dashboard_metrics(data)

    first, second, third, fourth = st.columns(4)

    first.metric("Records", f"{metrics['records']:,}")

    second.metric("Production (tonnes)", f"{metrics['production']:,.0f}")

    third.metric("Weighted yield (kg/ha)", f"{calculate_weighted_yield(data):,.2f}")

    fourth.metric("Harvested area (ha)", f"{metrics['area_harvested']:,.0f}")


# Calculate production and yield changes only for groups present at both endpoints.
def get_endpoint_growth(data: pd.DataFrame, group: str) -> pd.DataFrame:
    # Compare groups that have both endpoint years and report undefined growth for
    # zero baselines.
    first_year, last_year = int(data["year"].min()), int(data["year"].max())
    columns = [
        group,
        "first_year",
        "last_year",
        "production_first",
        "production_last",
        "production_growth_pct",
        "yield_first",
        "yield_last",
        "yield_growth_pct",
    ]
    if first_year == last_year:
        return pd.DataFrame(columns=columns)
    first = get_group_summary(data[data["year"].eq(first_year)], group)
    last = get_group_summary(data[data["year"].eq(last_year)], group)
    result = first.merge(last, on=group, suffixes=("_first", "_last"))
    result["first_year"], result["last_year"] = first_year, last_year
    for metric, target in [
        ("production", "production_growth_pct"),
        ("weighted_yield", "yield_growth_pct"),
    ]:
        initial = result[f"{metric}_first"]
        result[target] = (
            100 * (result[f"{metric}_last"] - initial) / initial.where(initial.ne(0))
        )
    result = result.rename(
        columns={
            "weighted_yield_first": "yield_first",
            "weighted_yield_last": "yield_last",
        }
    )
    return result[columns].sort_values("production_growth_pct", ascending=False)


# Turn the filtered results into planning suggestions with clear data limitations.
def show_planning_insights(data: pd.DataFrame) -> None:
    st.subheader("Agricultural planning insights")
    crop = get_group_summary(data, "item").iloc[0]
    area = get_group_summary(data, "area").iloc[0]
    st.markdown(
        f"- **Supply planning:** {crop['item']} leads selected crop output "
        f"({crop['production']:,.0f} tonnes); {area['area']} leads geographical "
        f"output ({area['production']:,.0f} tonnes). Review crop-specific "
        "production before allocating storage or transport.\n"
        "- **Resource allocation:** compare harvested area and weighted yield "
        "within the same crop and region over time; investigate falling yield "
        "before changing acreage.\n"
        "- **Data quality:** review flagged yield discrepancies and IQR outliers "
        "against source records before acting.\n"
        "- **Scenario planning:** use the production formula with independently "
        "estimated harvested area and yield; use regression as a comparison."
    )
    st.caption(
        "Historical observations are not causal evidence. Market prices, "
        "weather, soil, irrigation and policy data are not supplied."
    )


# Draw the summary metrics, trends, planning insights and filtered record table.
def show_overview(data: pd.DataFrame) -> None:
    st.header("Production Overview")

    show_metrics(data)

    st.caption(
        f"{data['area'].nunique()} geographical areas | "
        f"{data['item'].nunique()} crops | "
        f"{data['year'].min()}–{data['year'].max()}"
    )

    yearly = get_yearly_production(data)

    st.plotly_chart(
        px.line(
            yearly,
            x="year",
            y="production",
            markers=True,
            title="Yearly production (tonnes)",
        ).update_xaxes(dtick=1, tickformat="d")
    )

    show_planning_insights(data)

    st.subheader("Filtered crop records")
    st.dataframe(data)

    show_download(data, "filtered_crop_data.csv")


# Display production, weighted yield, harvested area and crop rankings.
def show_crop_analysis(data: pd.DataFrame) -> None:
    st.header("Crop Analysis")

    summary = get_group_summary(data, "item")
    counts = data.groupby("item").size().rename("record_count").reset_index()
    summary = summary.merge(counts, on="item")

    for column, title in [
        ("production", "Top crops by production"),
        ("weighted_yield", "Top crops by weighted yield"),
        ("area_harvested", "Top crops by harvested area"),
        ("record_count", "Most frequently recorded crops"),
    ]:
        chart_data = summary.nlargest(10, column)

        st.plotly_chart(px.bar(chart_data, x="item", y=column, title=title))

    st.subheader("Least cultivated and lowest-yield crops")
    st.caption(
        "Cultivation is measured by cumulative harvested hectares; yield is "
        "production-weighted kg/ha. Crop types are not directly comparable "
        "in efficiency."
    )
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            px.bar(
                summary.nsmallest(10, "area_harvested"),
                x="item",
                y="area_harvested",
                title="Lowest harvested area",
            )
        )
    with right:
        st.plotly_chart(
            px.bar(
                summary.nsmallest(10, "weighted_yield"),
                x="item",
                y="weighted_yield",
                title="Lowest weighted yield",
            )
        )
    st.dataframe(summary)
    show_download(summary, "crop_summary.csv")


# Compare geographical production and yield, including the world maps.
def show_geographical_analysis(data: pd.DataFrame) -> None:
    st.header("Geographical Analysis")

    summary = get_group_summary(data, "area")
    counts = data.groupby("area").size().rename("record_count").reset_index()
    summary = summary.merge(counts, on="area")

    st.plotly_chart(
        px.bar(
            summary.head(10),
            x="area",
            y="production",
            title="Top geographical areas by production",
        )
    )

    st.plotly_chart(
        px.bar(
            summary.nlargest(10, "weighted_yield"),
            x="area",
            y="weighted_yield",
            title="Top areas by weighted yield (kg/ha)",
        )
    )
    st.plotly_chart(
        px.bar(
            summary.nlargest(10, "record_count"),
            x="area",
            y="record_count",
            title="Geographical record distribution",
        )
    )
    audit_file = VISUAL_FOLDER / "geographical_mapping_audit.csv"

    if audit_file.is_file():
        audit = pd.read_csv(audit_file)

        if {"area", "iso_code"}.issubset(audit.columns):
            mapping = audit[["area", "iso_code"]].drop_duplicates()

            mapped = summary.merge(
                mapping, on="area", how="left", validate="one_to_one"
            )

            mapped = mapped.dropna(subset=["iso_code"])

            st.caption(f"Mapped areas: {len(mapped)}/{len(summary)}")

            for column, title in [
                ("production", "World crop production"),
                ("weighted_yield", "World weighted crop yield"),
            ]:
                st.plotly_chart(
                    px.choropleth(
                        mapped,
                        locations="iso_code",
                        color=column,
                        hover_name="area",
                        color_continuous_scale="Viridis",
                        title=title,
                    )
                )
        else:
            st.warning("Geographical mapping columns are missing.")
    else:
        st.warning("Geographical mapping audit is unavailable.")

    st.dataframe(summary)
    show_download(summary, "geographical_summary.csv")


# Plot year-by-year measurements and compare changes by crop and area.
def show_trend_analysis(data: pd.DataFrame) -> None:
    st.header("Trend Analysis")

    yearly = get_group_summary(data, "year").sort_values("year")

    for column in ["production", "area_harvested", "weighted_yield"]:
        st.plotly_chart(
            px.line(
                yearly,
                x="year",
                y=column,
                markers=True,
                title=column.replace("_", " ").title(),
            ).update_xaxes(dtick=1, tickformat="d")
        )

    growth = get_annual_growth(data)

    st.plotly_chart(
        px.bar(
            growth, x="year", y="growth", title="Annual production growth (%)"
        ).update_xaxes(dtick=1, tickformat="d")
    )

    for group in ["item", "area"]:
        top_groups = get_group_summary(data, group).head(5)

        comparison = get_group_summary(
            data[data[group].isin(top_groups[group])], ["year", group]
        ).sort_values("year")
        for metric, label in [
            ("production", "Production (tonnes)"),
            ("weighted_yield", "Weighted yield (kg/ha)"),
        ]:
            st.plotly_chart(
                px.line(
                    comparison,
                    x="year",
                    y=metric,
                    color=group,
                    markers=True,
                    title=f"{label} trends by {group}",
                ).update_xaxes(dtick=1, tickformat="d")
            )
        endpoint = get_endpoint_growth(data, group)
        st.subheader(f"Production and yield change by {group}")
        st.caption(
            "Only groups present in both endpoint years are compared; "
            "zero-baseline percentages are undefined."
        )
        if endpoint.empty:
            st.info("Select at least two observed years with comparable groups.")
        else:
            st.dataframe(endpoint)
            show_download(endpoint, f"{group}_endpoint_growth.csv")

    show_download(growth, "annual_growth.csv")


# Show descriptive statistics, relationships, IQR flags and yield discrepancies.
def show_advanced_analytics(data: pd.DataFrame) -> None:
    st.header("Advanced Analytics")
    st.subheader("Descriptive statistics")
    st.dataframe(
        data[["area_harvested", "yield", "production", "productivity_ratio"]].describe()
    )
    st.plotly_chart(
        px.scatter(
            data,
            x="area_harvested",
            y="yield",
            hover_data=["area", "item", "year"],
            title="Harvested area (ha) versus reported yield (kg/ha)",
        )
    )

    st.plotly_chart(
        px.imshow(
            get_correlations(data),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Correlation matrix",
        )
    )

    for column in ["area_harvested", "yield"]:
        st.plotly_chart(
            px.scatter(
                data,
                x=column,
                y="production",
                hover_data=["area", "item", "year"],
                title=f"{column} versus production",
            )
        )

    column = st.selectbox(
        "Outlier measurement", ["production", "yield", "area_harvested"]
    )

    outliers = get_outliers(data, column)

    st.metric("Crop-level IQR outliers", len(outliers))
    st.plotly_chart(px.box(data, y=column, title=f"Distribution of {column}"))
    st.caption(
        "The boxplot shows the pooled distribution; the reported IQR flags "
        "are calculated separately within each crop."
    )
    st.dataframe(outliers)
    show_download(outliers, "crop_outliers.csv")
    if not outliers.empty:
        hotspot = (
            outliers.groupby(["area", "year"])
            .size()
            .rename("flagged_records")
            .reset_index()
            .sort_values("flagged_records", ascending=False)
        )
        st.subheader("Anomaly review by area and year")
        st.dataframe(hotspot)
        show_download(hotspot, "anomaly_hotspots.csv")
        st.caption(
            "Investigate source corrections, changes in crop mix, weather, "
            "irrigation, policy or reporting practices. These possible causes "
            "cannot be verified from the supplied agricultural measurements."
        )

    comparison = data.copy()

    comparison["calculated_yield"] = (
        comparison["production"] * 1000 / comparison["area_harvested"]
    )

    fig = px.scatter(
        comparison,
        x="yield",
        y="calculated_yield",
        title="Reported versus calculated yield (kg/ha)",
    )
    upper = max(comparison["yield"].max(), comparison["calculated_yield"].max())
    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=upper,
        y1=upper,
        line={"dash": "dash", "color": "black"},
    )
    st.plotly_chart(fig)

    discrepancies = get_yield_discrepancies(data)

    st.metric("Yield discrepancies above 5%", len(discrepancies))
    st.dataframe(discrepancies)

    show_download(discrepancies, "yield_discrepancies.csv")

    st.info(
        "Correlation does not establish causation. "
        "Weather, soil and other environmental variables "
        "are not available in this dataset."
    )


# Load a saved report for the dashboard or show a warning if it is missing.
def show_csv_report(file_name: str) -> None:
    path = OUTPUT_FOLDER / file_name

    if not path.is_file():
        st.warning(f"Report unavailable: {file_name}")
        return

    data = pd.read_csv(path)

    st.dataframe(data)
    show_download(data, file_name)


# Display validation, independent test and formula-baseline results.
def show_machine_learning() -> None:
    st.header("Machine Learning")

    st.caption("Metrics refer to the full model evaluation dataset.")

    st.subheader("Validation results")
    show_csv_report("model_validation_results.csv")

    st.subheader("Independent test results")
    show_csv_report("model_test_results.csv")

    st.subheader("Production formula comparison")
    show_csv_report("model_baseline_comparison.csv")

    path = OUTPUT_FOLDER / "model_validation_results.csv"

    if path.is_file():
        results = pd.read_csv(path)

        st.plotly_chart(
            px.bar(
                results,
                x="model_name",
                y="r2_score",
                title="Model validation R² comparison",
            )
        )

    st.info(
        "Random Forest is the selected machine learning model. "
        "The production formula performs better when harvested "
        "area and yield are known. R² is not prediction accuracy."
    )


# Collect scenario inputs, display model and formula estimates, and offer CSV export.
def show_prediction(data: pd.DataFrame) -> None:
    # Keep the scenario inputs separate from the historical chart filters because the
    # estimates use an explicitly selected crop and area.
    st.header("Crop Production Prediction")

    st.caption(
        "Prediction options use the full analytical dataset. The formula is "
        "the recommended estimate for known area and yield."
    )

    areas = sorted(data["area"].astype(str).unique().tolist())

    area = st.selectbox("Geographical area", areas)

    area_data = data[data["area"].eq(area)]

    crops = sorted(area_data["item"].astype(str).unique().tolist())

    item = st.selectbox("Crop", crops)

    history = area_data[area_data["item"].eq(item)]

    minimum_year = int(data["year"].min())
    maximum_year = int(data["year"].max())

    with st.form("prediction_form"):
        year = st.number_input(
            "Year", min_value=minimum_year, max_value=2100, value=maximum_year, step=1
        )

        harvested_area = st.number_input(
            "Harvested area (hectares)",
            min_value=0.01,
            value=float(history["area_harvested"].median()),
            key=f"prediction_area_{area}_{item}",
        )

        crop_yield = st.number_input(
            "Expected yield (kg/ha)",
            min_value=0.0,
            value=float(history["yield"].median()),
            key=f"prediction_yield_{area}_{item}",
        )

        submitted = st.form_submit_button("Predict production")

    if submitted:
        try:
            formula = calculate_formula_production(
                float(harvested_area), float(crop_yield)
            )

            st.metric("Production formula (tonnes)", f"{formula:,.2f}")

            model = load_prediction_model(MODEL_FILE, MODEL_FILE.stat().st_mtime_ns)

            prediction = predict_production(
                model, area, item, int(year), float(harvested_area), float(crop_yield)
            )

            st.metric("Random Forest prediction (tonnes)", f"{prediction:,.2f}")

            if year > maximum_year:
                st.warning(
                    "The selected year is outside the training "
                    "dataset's historical range."
                )

            if (
                harvested_area > history["area_harvested"].max()
                or harvested_area < history["area_harvested"].min()
                or crop_yield > history["yield"].max()
                or crop_yield < history["yield"].min()
            ):
                st.warning(
                    "Some inputs are outside the historical range "
                    "for this crop and geographical area."
                )

            result = pd.DataFrame(
                {
                    "area": [area],
                    "item": [item],
                    "year": [year],
                    "area_harvested": [harvested_area],
                    "yield": [crop_yield],
                    "random_forest_prediction": [prediction],
                    "formula_prediction": [formula],
                }
            )

            st.dataframe(result)
            show_download(result, "crop_prediction.csv")

        except Exception as error:
            st.error(f"Prediction error: {error}")

    st.info(
        "These are conditional production estimates based on "
        "supplied harvested area and expected yield. "
        "They are not independent future production forecasts."
    )


# List available reports or show only the audit-related ones for Data Quality.
def show_reports(audit_only: bool = False) -> None:
    st.header("Data Quality" if audit_only else "Reports")
    st.caption(
        "For the current package, select readability_validation.txt. "
        "Earlier validation reports describe the original project environment."
    )

    extensions = {".csv", ".txt", ".png", ".html"}

    files = sorted(
        path
        for path in OUTPUT_FOLDER.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
        and (
            not audit_only
            or any(
                word in path.name.lower()
                for word in ["audit", "verification", "validation"]
            )
        )
    )

    if not files:
        st.warning("No reports are available.")
        return

    selected = st.selectbox(
        "Select report",
        [str(path.relative_to(OUTPUT_FOLDER)) for path in files],
        key="audit_report" if audit_only else "saved_report",
    )

    path = OUTPUT_FOLDER / selected

    if path.suffix == ".csv":
        st.dataframe(pd.read_csv(path))

    elif path.suffix == ".txt":
        st.code(path.read_text(encoding="utf-8"), language="text")

    elif path.suffix == ".png":
        st.image(str(path))

    elif path.suffix == ".html":
        st.caption("Download and open this interactive map.")

    mime_types = {
        ".csv": "text/csv",
        ".txt": "text/plain",
        ".png": "image/png",
        ".html": "text/html",
    }

    st.download_button(
        "Download selected report",
        data=path.read_bytes(),
        file_name=path.name,
        mime=mime_types[path.suffix],
    )


# Route each navigation choice to its page and apply filters where relevant.
def run_dashboard(dataframe: pd.DataFrame) -> None:
    # Model evaluation and saved reports use their full result sets; the analytical
    # pages use the current sidebar filters.
    st.title("Crop Production Dashboard")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "Crop Analysis",
            "Geographical Analysis",
            "Trend Analysis",
            "Advanced Analytics",
            "Machine Learning",
            "Crop Prediction",
            "Reports",
            "Data Quality",
        ],
    )

    if page == "Machine Learning":
        show_machine_learning()
        return

    if page == "Crop Prediction":
        show_prediction(dataframe)
        return

    if page == "Reports":
        show_reports()
        return

    if page == "Data Quality":
        show_reports(audit_only=True)
        return

    areas, items, start_year, end_year = show_sidebar_filters(dataframe)

    filtered = filter_crop_data(dataframe, areas, items, start_year, end_year)

    if filtered.empty:
        st.warning("No records match the selected filters.")
        return

    if page == "Overview":
        show_overview(filtered)

    elif page == "Crop Analysis":
        show_crop_analysis(filtered)

    elif page == "Geographical Analysis":
        show_geographical_analysis(filtered)

    elif page == "Trend Analysis":
        show_trend_analysis(filtered)

    elif page == "Advanced Analytics":
        show_advanced_analytics(filtered)


# Configure Streamlit, load and validate the selected CSV or MySQL source, and launch
# the dashboard.
def main() -> None:
    # Validate the bundled CSV first. MySQL mode must also pass the database-to-CSV
    # consistency check.
    st.set_page_config(
        page_title="Crop Production Dashboard", page_icon="🌾", layout="wide"
    )

    try:
        csv_data = load_crop_data(DATA_FILE)
        validate_crop_data(csv_data)

    except Exception as error:
        st.error(f"Analytical dataset error: {error}")
        st.stop()
        return

    st.sidebar.header("Data Source")

    source = st.sidebar.radio("Select data source", ["Analytical CSV", "MySQL"])

    data = csv_data

    if source == "MySQL":
        password = st.sidebar.text_input("MySQL password", type="password")

        if not password:
            st.info("Enter your MySQL password to connect.")
            return

        try:
            data = load_mysql_data(password)
            verify_source_data(data, csv_data)

            st.sidebar.success("MySQL and analytical CSV consistency: PASS")

        except Exception as error:
            st.error(f"MySQL verification failed: {error}")
            return

    st.sidebar.success(f"{len(data):,} analytical records loaded")

    run_dashboard(data)


if __name__ == "__main__":
    main()
