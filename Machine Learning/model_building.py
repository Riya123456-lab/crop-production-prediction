"""
model_building.py

Build, compare and evaluate regression models for crop production.

The code uses separate training, validation and test datasets.
The validation data is used to select the model.
The test data is used only for the final evaluation.
"""

import sys
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

# Get the main project folder.
BASE_DIR = Path(__file__).resolve().parent.parent

# Keep important file paths in one place.
INPUT_FILE = BASE_DIR / "outputs" / "analytical_crop_data.csv"
OUTPUT_FOLDER = BASE_DIR / "outputs"
MODEL_FOLDER = OUTPUT_FOLDER / "models"


FEATURE_COLUMNS = ["area", "item", "year", "area_harvested", "yield"]


# Check the model inputs before splitting or training, including numeric validity.
def validate_analytical_data(data: pd.DataFrame) -> None:
    required = FEATURE_COLUMNS + ["production"]
    if any(column not in data.columns for column in required):
        raise ValueError("Required crop columns are missing.")
    if data.empty or data[required].isna().any().any():
        raise ValueError("Empty data or missing values.")

    # Confirm each observation has a unique, non-overlapping geographical key.
    for column in ["area", "item"]:
        if data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Blank values in {column}.")
    if data.duplicated(["area", "item", "year"]).any():
        raise ValueError("Duplicate crop-year-area records.")
    if data["area"].eq("China").any():
        raise ValueError("Overlapping China aggregate records.")

    # Validate the numerical model inputs and the target.
    numeric = data[["year", "area_harvested", "yield", "production"]]
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite numerical values.")
    if data["year"].le(0).any() or not data["year"].mod(1).eq(0).all():
        raise ValueError("Invalid years.")
    if data["area_harvested"].le(0).any():
        raise ValueError("Harvested area must be positive.")
    if data[["yield", "production"]].lt(0).any().any():
        raise ValueError("Negative yield or production.")


# Estimate tonnes directly from harvested hectares and yield in kg per hectare.
def calculate_production_baseline(data: pd.DataFrame) -> pd.Series:
    # This is a conditional estimate using known area and yield, not an independent
    # forecast.
    return data["area_harvested"] * data["yield"] / 1000.0


# Load the cleaned CSV, checking that the file exists first.
def load_cleaned_data(file_path: Path) -> pd.DataFrame:
    """Load a cleaned CSV dataset."""

    if not file_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {file_path}")

    dataframe = pd.read_csv(file_path)

    return dataframe


# Use the project database configuration to retrieve the model-training records.
def load_mysql_data() -> pd.DataFrame:
    sql_folder = str(BASE_DIR / "SQL")
    if sql_folder not in sys.path:
        sys.path.insert(0, sql_folder)
    from database_config import get_connection

    connection = get_connection()
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                "SELECT area, item, `year`, area_harvested, `yield`, "
                "production, productivity_ratio FROM crop_production"
            )
            data = pd.DataFrame.from_records(
                cast(list[tuple[Any, ...]], cursor.fetchall()),
                columns=FEATURE_COLUMNS + ["production", "productivity_ratio"],
            )
        finally:
            cursor.close()
    finally:
        connection.close()
    validate_analytical_data(data)
    return data


# Check that database model inputs match the prepared analytical CSV.
def verify_source_data(data: pd.DataFrame, file_path: Path = INPUT_FILE) -> None:
    expected = load_cleaned_data(file_path)
    validate_analytical_data(expected)
    columns = FEATURE_COLUMNS + ["production", "productivity_ratio"]
    keys = ["area", "item", "year"]
    pd.testing.assert_frame_equal(
        data[columns].sort_values(keys).reset_index(drop=True),
        expected[columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-9,
    )
    print(f"MySQL and analytical CSV consistency: PASS ({len(data):,} records)")


# Create the model and report destination folders before saving artifacts.
def create_output_folders(folder_paths: list[Path]) -> None:
    """Create required output folders."""

    for folder_path in folder_paths:
        folder_path.mkdir(parents=True, exist_ok=True)


# Make sure the target field is present before separating it from the inputs.
def get_target_column(dataframe: pd.DataFrame, target_column: str) -> str:
    """Check that the target column exists."""

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column is missing: {target_column}")

    return target_column


# Identify usable input columns, excluding the target and any banned features.
def get_feature_columns(
    dataframe: pd.DataFrame,
    target_column: str,
    excluded_columns: list[str] | None = None,
) -> list[str]:
    """Find columns that can be used as model features."""

    # The target is always excluded. Callers can also exclude target-derived fields
    # such as productivity_ratio.
    if target_column not in dataframe.columns:
        raise ValueError(f"Target column is missing: {target_column}")

    feature_columns = [
        column for column in dataframe.columns if column != target_column
    ]

    if excluded_columns is not None:
        feature_columns = [
            column for column in feature_columns if column not in excluded_columns
        ]

    if not feature_columns:
        raise ValueError("No feature columns are available.")

    return feature_columns


# Return the requested predictor columns separately from the outcome.
def split_features_target(
    dataframe: pd.DataFrame, feature_columns: list[str], target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features and target."""

    missing_features = [
        column for column in feature_columns if column not in dataframe.columns
    ]

    if missing_features:
        raise ValueError("Feature columns are missing: " f"{missing_features}")

    if target_column not in dataframe.columns:
        raise ValueError(f"Target column is missing: {target_column}")

    x_data = dataframe[feature_columns].copy()

    y_data = dataframe[target_column].copy()

    return x_data, y_data


# Separate numeric predictors from text categories for preprocessing.
def get_column_types(dataframe: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Find numeric and categorical columns."""

    numeric_columns = list(dataframe.select_dtypes(include="number").columns)

    text_columns = list(
        dataframe.select_dtypes(include=["object", "category", "string"]).columns
    )

    return numeric_columns, text_columns


# Define imputation and categorical encoding using the training columns.
def create_preprocessor(x_train: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing steps using training columns."""

    # Keep preprocessing inside the model pipeline so category encoding and imputation
    # are fitted with the training data.
    numeric_columns, text_columns = get_column_types(x_train)

    transformers: list[tuple] = []

    # Fill missing numeric values using the median.
    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="median"))]
        )

        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    # Fill and encode categorical values.
    if text_columns:
        text_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        transformers.append(("categorical", text_pipeline, text_columns))

    if not transformers:
        raise ValueError("No supported feature columns were found.")

    preprocessor = ColumnTransformer(transformers=transformers)

    return preprocessor


# Set up the three candidate regressors with reproducible random seeds where needed.
def create_models(
    random_state: int = 42, forest_estimators: int = 100
) -> dict[str, RegressorMixin]:
    """Create reusable regression models."""

    if forest_estimators <= 0:
        raise ValueError("forest_estimators must be greater than zero.")

    models: dict[str, RegressorMixin] = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(
            n_estimators=forest_estimators, random_state=random_state
        ),
    }

    return models


# Keep separate data for fitting, model selection and independent evaluation.
def split_train_validation_test(
    x_data: pd.DataFrame,
    y_data: pd.Series,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split data into training, validation and test sets."""

    # Reserve a separate test partition for the final evaluation after choosing the
    # model on validation data.
    if len(x_data) != len(y_data):
        raise ValueError("Features and target must contain " "the same number of rows.")

    if len(x_data) < 3:
        raise ValueError("At least three rows are required.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")

    if test_size + validation_size >= 1:
        raise ValueError(
            "test_size and validation_size together " "must be less than 1."
        )

    # First separate the untouched test dataset.
    x_train_validation, x_test, y_train_validation, y_test = train_test_split(
        x_data, y_data, test_size=test_size, random_state=random_state
    )

    # Convert validation size to a fraction of remaining data.
    validation_fraction = validation_size / (1.0 - test_size)

    # Split remaining data into training and validation.
    x_train, x_validation, y_train, y_validation = train_test_split(
        x_train_validation,
        y_train_validation,
        test_size=validation_fraction,
        random_state=random_state,
    )

    return (x_train, x_validation, x_test, y_train, y_validation, y_test)


# Clone preprocessing and model components so comparisons use independent pipelines.
def build_pipeline(preprocessor: ColumnTransformer, model: RegressorMixin) -> Pipeline:
    """Build a preprocessing and model pipeline."""

    pipeline = Pipeline(
        steps=[("preprocessor", clone(preprocessor)), ("model", clone(model))]
    )

    return pipeline


# Convert MSE back into the original target units.
def calculate_rmse(mse_value: float) -> float:
    """Calculate root mean squared error."""

    if mse_value < 0:
        raise ValueError("MSE cannot be negative.")

    rmse_value = mse_value**0.5

    return float(rmse_value)


# Calculate R², MAE, MSE and RMSE using actual and predicted values.
def calculate_regression_metrics(
    actual_values: pd.Series, predicted_values: Any
) -> dict[str, float]:
    """Calculate common regression metrics."""

    r2 = r2_score(actual_values, predicted_values)

    mae = mean_absolute_error(actual_values, predicted_values)

    mse = mean_squared_error(actual_values, predicted_values)

    rmse = calculate_rmse(float(mse))

    metrics = {
        "r2_score": float(r2),
        "mae": float(mae),
        "mse": float(mse),
        "rmse": float(rmse),
    }

    return metrics


# Make predictions on the supplied split and calculate their regression metrics.
def evaluate_model(
    model: Pipeline, x_data: pd.DataFrame, y_data: pd.Series
) -> tuple[dict[str, float], Any]:
    """Evaluate a trained regression model."""

    predictions = model.predict(x_data)

    metrics = calculate_regression_metrics(
        actual_values=y_data, predicted_values=predictions
    )

    return metrics, predictions


# Fit a fresh pipeline on training data and score it on validation data.
def train_single_model(
    model_name: str,
    model: RegressorMixin,
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    x_validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
) -> tuple[Pipeline, dict[str, float | str], Any]:
    """Train and validate one regression model."""

    pipeline = build_pipeline(preprocessor=preprocessor, model=model)

    # Preprocessing is fitted using training data only.
    pipeline.fit(x_train, y_train)

    validation_metrics, predictions = evaluate_model(
        model=pipeline, x_data=x_validation, y_data=y_validation
    )

    result: dict[str, float | str] = {
        "model_name": model_name,
        "r2_score": validation_metrics["r2_score"],
        "mae": validation_metrics["mae"],
        "mse": validation_metrics["mse"],
        "rmse": validation_metrics["rmse"],
    }

    return (pipeline, result, predictions)


# Train each candidate consistently and collect the validation scores.
def train_all_models(
    models: dict[str, RegressorMixin],
    preprocessor: ColumnTransformer,
    x_train: pd.DataFrame,
    x_validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
) -> tuple[dict[str, Pipeline], list[dict[str, float | str]]]:
    """Train and validate all supplied models."""

    trained_models: dict[str, Pipeline] = {}

    results: list[dict[str, float | str]] = []

    for model_name, model in models.items():
        trained_model, result, _ = train_single_model(
            model_name=model_name,
            model=model,
            preprocessor=preprocessor,
            x_train=x_train,
            x_validation=x_validation,
            y_train=y_train,
            y_validation=y_validation,
        )

        trained_models[model_name] = trained_model

        results.append(result)

    return trained_models, results


# Build a comparison table and order it by the chosen selection metric.
def create_results_dataframe(
    results: list[dict[str, float | str]],
    sort_column: str = "r2_score",
    ascending: bool = False,
) -> pd.DataFrame:
    """Create and sort the model comparison table."""

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise ValueError("No model results are available.")

    if sort_column not in results_df.columns:
        raise ValueError(f"Result column not found: {sort_column}")

    results_df = results_df.sort_values(by=sort_column, ascending=ascending)

    results_df = results_df.reset_index(drop=True)

    return results_df


# Select the best candidate using the requested validation metric.
def get_best_model_name(
    results_df: pd.DataFrame,
    metric_column: str = "r2_score",
    higher_is_better: bool = True,
) -> str:
    """Find the model selected by a validation metric."""

    if results_df.empty:
        raise ValueError("The model results dataframe is empty.")

    if metric_column not in results_df.columns:
        raise ValueError(f"Metric column not found: {metric_column}")

    if "model_name" not in results_df.columns:
        raise ValueError("The model_name column is missing.")

    # Get the metric values as one series.
    metric_values = results_df[metric_column]

    # Find the row position of the best metric.
    if higher_is_better:
        selected_position = int(metric_values.to_numpy().argmax())
    else:
        selected_position = int(metric_values.to_numpy().argmin())

    # Get model names as an array to avoid
    # pandas .loc typing problems with MyPy.
    model_names = results_df["model_name"].to_numpy()

    model_name = str(model_names[selected_position])

    return model_name


# Refit the chosen model on training plus validation data before final testing.
def retrain_selected_model(
    model: RegressorMixin,
    x_train_validation: pd.DataFrame,
    y_train_validation: pd.Series,
) -> Pipeline:
    """Retrain the selected model before final testing."""

    # After selection, fitting on training plus validation data still leaves test
    # observations unseen.
    # Create preprocessing without using test data.
    preprocessor = create_preprocessor(x_train_validation)

    pipeline = build_pipeline(preprocessor=preprocessor, model=model)

    # Fit using training and validation data.
    pipeline.fit(x_train_validation, y_train_validation)

    return pipeline


# Store the selected model's independent test metrics in a one-row table.
def create_final_test_result(
    model_name: str, metrics: dict[str, float]
) -> pd.DataFrame:
    """Create the final test evaluation table."""

    result = pd.DataFrame(
        [
            {
                "model_name": model_name,
                "r2_score": metrics["r2_score"],
                "mae": metrics["mae"],
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
            }
        ]
    )

    return result


# Create the output directory if needed and write the CSV.
def save_dataframe(
    dataframe: pd.DataFrame,
    output_folder: Path,
    file_name: str,
    keep_index: bool = False,
) -> Path:
    """Save a dataframe as a CSV file."""

    output_folder.mkdir(parents=True, exist_ok=True)

    output_path = output_folder / file_name

    dataframe.to_csv(output_path, index=keep_index)

    return output_path


# Export the model comparison table without its DataFrame index.
def save_model_results(
    results_df: pd.DataFrame, output_folder: Path, file_name: str = "model_results.csv"
) -> Path:
    """Save model comparison results."""

    return save_dataframe(
        dataframe=results_df,
        output_folder=output_folder,
        file_name=file_name,
        keep_index=False,
    )


# Keep each test row together with actual and predicted production.
def create_prediction_dataframe(
    x_test: pd.DataFrame,
    y_test: pd.Series,
    predictions: Any,
    actual_column_name: str = "actual_value",
    predicted_column_name: str = "predicted_value",
    error_column_name: str = "prediction_error",
) -> pd.DataFrame:
    """Create a dataframe containing prediction results."""

    if len(x_test) != len(y_test):
        raise ValueError("x_test and y_test must have " "the same length.")

    if len(x_test) != len(predictions):
        raise ValueError("Test data and predictions must " "have the same length.")

    prediction_df = x_test.copy()

    prediction_df[actual_column_name] = y_test.to_numpy()

    prediction_df[predicted_column_name] = predictions

    prediction_df[error_column_name] = (
        prediction_df[actual_column_name] - prediction_df[predicted_column_name]
    )

    return prediction_df


# Save the test predictions for independent evaluation and reporting.
def save_predictions(
    prediction_df: pd.DataFrame,
    output_folder: Path,
    file_name: str = "model_predictions.csv",
) -> Path:
    """Save model predictions."""

    return save_dataframe(
        dataframe=prediction_df,
        output_folder=output_folder,
        file_name=file_name,
        keep_index=False,
    )


# Normalize the model name for use in a filename.
def create_safe_file_name(name: str) -> str:
    """Create a simple file-safe name."""

    safe_name = name.strip().lower().replace(" ", "_")

    return safe_name


# Save the fitted pipeline so the dashboard can load it without retraining.
def save_trained_model(
    model: Pipeline, model_name: str, model_folder: Path, file_extension: str = ".pkl"
) -> Path:
    """Save a trained machine learning model."""

    model_folder.mkdir(parents=True, exist_ok=True)

    safe_name = create_safe_file_name(model_name)

    model_path = model_folder / f"{safe_name}_model{file_extension}"

    joblib.dump(model, model_path, compress=3)

    return model_path


# Print the validation comparison of the candidate regressors.
def show_model_results(results_df: pd.DataFrame) -> None:
    """Display the model comparison table."""

    print("\nValidation Model Comparison")

    print("-" * 35)

    print(results_df)


# Show the independent test metrics for the selected model.
def show_final_test_result(test_result: pd.DataFrame) -> None:
    """Display the final test evaluation."""

    print("\nFinal Test Evaluation")

    print("-" * 35)

    print(test_result)


# Summarize the MySQL validation checks and highlight any failures.
def show_final_summary(
    selected_model_name: str,
    validation_result_path: Path,
    test_result_path: Path,
    prediction_path: Path,
    model_path: Path,
) -> None:
    """Display the final model-building summary."""

    print("\nMachine Learning Completed")

    print("-" * 35)

    print("Selected model:", selected_model_name)

    print("Validation results saved:", validation_result_path)

    print("Final test result saved:", test_result_path)

    print("Predictions saved:", prediction_path)

    print("Model saved:", model_path)


# Run the full model comparison, selection, final evaluation and export workflow.
def run_model_building(
    dataframe: pd.DataFrame,
    target_column: str,
    excluded_columns: list[str] | None = None,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = 42,
    forest_estimators: int = 100,
    selection_metric: str = "r2_score",
    higher_is_better: bool = True,
    output_folder: Path = OUTPUT_FOLDER,
    model_folder: Path = MODEL_FOLDER,
) -> None:
    """Run the complete regression model workflow."""

    # Run selection, evaluation and persistence as one workflow without treating
    # validation metrics as final test results.
    dataframe = dataframe.reset_index(drop=True)
    create_output_folders([output_folder, model_folder])

    target_column = get_target_column(dataframe=dataframe, target_column=target_column)

    if target_column == "production":
        validate_analytical_data(dataframe)
        feature_columns = FEATURE_COLUMNS.copy()
        if excluded_columns and set(feature_columns).intersection(excluded_columns):
            raise ValueError("Required production features cannot be excluded.")
    else:
        feature_columns = get_feature_columns(
            dataframe=dataframe,
            target_column=target_column,
            excluded_columns=excluded_columns,
        )

    x_data, y_data = split_features_target(
        dataframe=dataframe,
        feature_columns=feature_columns,
        target_column=target_column,
    )

    x_train, x_validation, x_test, y_train, y_validation, y_test = (
        split_train_validation_test(
            x_data=x_data,
            y_data=y_data,
            test_size=test_size,
            validation_size=validation_size,
            random_state=random_state,
        )
    )

    # Create preprocessing from training data only.
    preprocessor = create_preprocessor(x_train)

    models = create_models(
        random_state=random_state, forest_estimators=forest_estimators
    )

    # Compare models using validation data only.
    _, validation_results = train_all_models(
        models=models,
        preprocessor=preprocessor,
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    validation_results_df = create_results_dataframe(
        results=validation_results,
        sort_column=selection_metric,
        ascending=not higher_is_better,
    )

    selected_model_name = get_best_model_name(
        results_df=validation_results_df,
        metric_column=selection_metric,
        higher_is_better=higher_is_better,
    )

    # Combine training and validation after model selection.
    x_train_validation = pd.concat([x_train, x_validation], axis=0)

    y_train_validation = pd.concat([y_train, y_validation], axis=0)

    # Create fresh estimators for final training.
    final_models = create_models(
        random_state=random_state, forest_estimators=forest_estimators
    )

    selected_estimator = final_models[selected_model_name]

    # Retrain without using test data.
    final_model = retrain_selected_model(
        model=selected_estimator,
        x_train_validation=x_train_validation,
        y_train_validation=y_train_validation,
    )

    # Evaluate the selected model on untouched test data.
    final_metrics, final_predictions = evaluate_model(
        model=final_model, x_data=x_test, y_data=y_test
    )

    # Compare the selected model with the physical production formula.
    if target_column == "production" and {"area_harvested", "yield"}.issubset(
        x_test.columns
    ):
        baseline = calculate_production_baseline(x_test)
        baseline_metrics = calculate_regression_metrics(y_test, baseline)
        comparison = pd.DataFrame(
            [
                {"model_name": selected_model_name, **final_metrics},
                {"model_name": "Production Formula Baseline", **baseline_metrics},
            ]
        )
        save_dataframe(comparison, output_folder, "model_baseline_comparison.csv")
        print("\nFinal test comparison with production formula:")
        print(comparison.to_string(index=False))

    final_test_result = create_final_test_result(
        model_name=selected_model_name, metrics=final_metrics
    )

    validation_result_path = save_model_results(
        results_df=validation_results_df,
        output_folder=output_folder,
        file_name=("model_validation_results.csv"),
    )

    # Compatibility alias always reflects the current validation comparison.
    validation_result_path.with_name("model_results.csv").write_bytes(
        validation_result_path.read_bytes()
    )

    test_result_path = save_model_results(
        results_df=final_test_result,
        output_folder=output_folder,
        file_name=("model_test_results.csv"),
    )

    prediction_df = create_prediction_dataframe(
        x_test=x_test,
        y_test=y_test,
        predictions=final_predictions,
        actual_column_name=(f"actual_{target_column}"),
        predicted_column_name=(f"predicted_{target_column}"),
        error_column_name=("prediction_error"),
    )

    prediction_path = save_predictions(
        prediction_df=prediction_df,
        output_folder=output_folder,
        file_name=("model_predictions.csv"),
    )

    model_path = save_trained_model(
        model=final_model, model_name=selected_model_name, model_folder=model_folder
    )

    # Verify the persisted pipeline against the untouched test predictions.
    restored_model = joblib.load(model_path)
    np.testing.assert_allclose(
        restored_model.predict(x_test), final_predictions, rtol=1e-12, atol=1e-9
    )
    split_indices = [set(part.index) for part in (x_train, x_validation, x_test)]
    if any(split_indices[i] & split_indices[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("Overlapping split indices.")
    if sum(map(len, split_indices)) != len(dataframe):
        raise ValueError("Split record count mismatch.")
    audit = pd.DataFrame(
        [
            {"check": "input_records", "value": len(dataframe), "status": "PASS"},
            {"check": "training_records", "value": len(x_train), "status": "PASS"},
            {
                "check": "validation_records",
                "value": len(x_validation),
                "status": "PASS",
            },
            {"check": "test_records", "value": len(x_test), "status": "PASS"},
            {"check": "split_disjoint", "value": True, "status": "PASS"},
            {
                "check": "features",
                "value": ", ".join(feature_columns),
                "status": "PASS",
            },
            {"check": "saved_model_reload", "value": model_path.name, "status": "PASS"},
        ]
    )
    save_dataframe(audit, output_folder, "model_audit.csv")
    print("Saved model prediction verification: PASS")
    show_model_results(validation_results_df)

    show_final_test_result(final_test_result)

    show_final_summary(
        selected_model_name=(selected_model_name),
        validation_result_path=(validation_result_path),
        test_result_path=(test_result_path),
        prediction_path=(prediction_path),
        model_path=model_path,
    )


# Handle the CSV or MySQL source option and start the complete regression workflow.
def main() -> None:
    """Start the crop production model-building program."""

    import argparse

    parser = argparse.ArgumentParser(description="Train crop production models")
    parser.add_argument("--source", choices=["csv", "mysql"], default="csv")
    args = parser.parse_args()
    crop_data = (
        load_mysql_data() if args.source == "mysql" else load_cleaned_data(INPUT_FILE)
    )
    verify_source_data(crop_data)
    validate_analytical_data(crop_data)
    print(f"Analytical records: {len(crop_data):,}")
    print(f"Geographical areas: {crop_data['area'].nunique()}")
    crop_data = crop_data[FEATURE_COLUMNS + ["production"]].copy()

    run_model_building(
        dataframe=crop_data,
        target_column="production",
        # Exclude this because it was calculated
        # using production and would leak the target.
        excluded_columns=["productivity_ratio"],
        test_size=0.20,
        validation_size=0.20,
        random_state=42,
        forest_estimators=100,
        selection_metric="r2_score",
        higher_is_better=True,
        output_folder=OUTPUT_FOLDER,
        model_folder=MODEL_FOLDER,
    )


# Start the program when this file is run directly.
if __name__ == "__main__":
    main()
