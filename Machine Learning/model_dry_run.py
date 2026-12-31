"""
dry_run_model_building.py

Dry run for the reusable functions in model_building.py.

This file uses a small dummy crop dataset.
It does not use the real project dataset.
"""

import pandas as pd

from model_building import (
    build_pipeline,
    calculate_regression_metrics,
    calculate_rmse,
    create_final_test_result,
    create_models,
    create_prediction_dataframe,
    create_preprocessor,
    create_results_dataframe,
    evaluate_model,
    get_best_model_name,
    get_column_types,
    get_feature_columns,
    get_target_column,
    split_features_target,
    split_train_validation_test,
    train_all_models,
)


def create_dummy_data() -> pd.DataFrame:
    """Create dummy crop data for testing."""

    # Repeated region and crop categories over several years give the preprocessing
    # and split checks enough variation.
    dummy_data = pd.DataFrame(
        {
            "area": [
                "Region A",
                "Region A",
                "Region B",
                "Region B",
                "Region C",
                "Region C",
            ]
            * 5,
            "item": ["Wheat", "Rice", "Wheat", "Rice", "Wheat", "Rice"] * 5,
            "year": [
                2020,
                2020,
                2020,
                2020,
                2020,
                2020,
                2021,
                2021,
                2021,
                2021,
                2021,
                2021,
                2022,
                2022,
                2022,
                2022,
                2022,
                2022,
                2023,
                2023,
                2023,
                2023,
                2023,
                2023,
                2024,
                2024,
                2024,
                2024,
                2024,
                2024,
            ],
            "area_harvested": [
                10,
                15,
                20,
                25,
                30,
                35,
                12,
                17,
                22,
                27,
                32,
                37,
                14,
                19,
                24,
                29,
                34,
                39,
                16,
                21,
                26,
                31,
                36,
                41,
                18,
                23,
                28,
                33,
                38,
                43,
            ],
            "yield": [
                100,
                120,
                110,
                130,
                115,
                135,
                105,
                125,
                115,
                135,
                120,
                140,
                110,
                130,
                120,
                140,
                125,
                145,
                115,
                135,
                125,
                145,
                130,
                150,
                120,
                140,
                130,
                150,
                135,
                155,
            ],
            "production": [
                100,
                180,
                220,
                325,
                345,
                475,
                126,
                213,
                253,
                365,
                384,
                518,
                154,
                247,
                288,
                406,
                425,
                566,
                184,
                284,
                325,
                450,
                468,
                615,
                216,
                322,
                364,
                495,
                513,
                667,
            ],
        }
    )

    # Add a target-derived column so we can verify
    # that it is excluded from model features.
    dummy_data["productivity_ratio"] = (
        dummy_data["production"] / dummy_data["area_harvested"]
    )

    return dummy_data


# Stop when a required check fails.
def check_result(condition: bool, message: str) -> None:
    """Stop the dry run when a check fails."""

    if not condition:
        raise AssertionError(message)


def dry_run_feature_selection(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Check target and feature selection."""

    # The productivity ratio contains production, so excluding it prevents a
    # target-derived predictor.
    print("\n1. Testing feature selection")
    print("-" * 40)

    target_column = get_target_column(dataframe=data, target_column="production")

    check_result(target_column == "production", "Target column check failed.")

    feature_columns = get_feature_columns(
        dataframe=data,
        target_column=target_column,
        excluded_columns=["productivity_ratio"],
    )

    print("Selected features:", feature_columns)

    check_result(
        "production" not in feature_columns, "Target column was included in features."
    )

    check_result(
        "productivity_ratio" not in feature_columns,
        ("Target-derived productivity_ratio " "was included in features."),
    )

    x_data, y_data = split_features_target(
        dataframe=data, feature_columns=feature_columns, target_column=target_column
    )

    check_result(len(x_data) == len(data), "Feature row count is incorrect.")

    check_result(len(y_data) == len(data), "Target row count is incorrect.")

    print("Feature selection: PASSED")

    return x_data, y_data


def dry_run_column_types(x_data: pd.DataFrame) -> None:
    """Check numeric and categorical detection."""

    # Year, hectares and yield are numeric; area and crop labels need categorical
    # handling.
    print("\n2. Testing column types")
    print("-" * 40)

    numeric_columns, text_columns = get_column_types(x_data)

    print("Numeric columns:", numeric_columns)

    print("Text columns:", text_columns)

    check_result("year" in numeric_columns, "Year was not detected as numeric.")

    check_result(
        "area_harvested" in numeric_columns,
        ("area_harvested was not detected " "as numeric."),
    )

    check_result("yield" in numeric_columns, "Yield was not detected as numeric.")

    check_result("area" in text_columns, "Area was not detected as text.")

    check_result("item" in text_columns, "Item was not detected as text.")

    print("Column type detection: PASSED")


def dry_run_data_split(
    x_data: pd.DataFrame, y_data: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Check the train, validation and test split."""

    # Use a small controlled sample to check that each row is assigned to the intended
    # partition.
    print("\n3. Testing data split")
    print("-" * 40)

    x_train, x_validation, x_test, y_train, y_validation, y_test = (
        split_train_validation_test(
            x_data=x_data,
            y_data=y_data,
            test_size=0.20,
            validation_size=0.20,
            random_state=42,
        )
    )

    print("Training rows:", len(x_train))

    print("Validation rows:", len(x_validation))

    print("Test rows:", len(x_test))

    total_rows = len(x_train) + len(x_validation) + len(x_test)

    check_result(total_rows == len(x_data), "The split lost or duplicated rows.")

    check_result(len(x_train) == len(y_train), "Training X and y lengths do not match.")

    check_result(
        len(x_validation) == len(y_validation),
        ("Validation X and y lengths " "do not match."),
    )

    check_result(len(x_test) == len(y_test), "Test X and y lengths do not match.")

    print("Data split: PASSED")

    return (x_train, x_validation, x_test, y_train, y_validation, y_test)


def dry_run_preprocessor(x_train: pd.DataFrame) -> None:
    """Check preprocessing creation."""

    # Check that the transformation works on training features before attempting model
    # fitting.
    print("\n4. Testing preprocessor")
    print("-" * 40)

    preprocessor = create_preprocessor(x_train)

    check_result(preprocessor is not None, "Preprocessor was not created.")

    print("Preprocessor created successfully.")
    print("Preprocessor: PASSED")


def dry_run_rmse() -> None:
    """Check the RMSE calculation."""

    # Use a simple expected value to check the square-root conversion independently of
    # training.
    print("\n5. Testing RMSE")
    print("-" * 40)

    mse_value = 25.0

    rmse_value = calculate_rmse(mse_value)

    print("MSE:", mse_value)

    print("RMSE:", rmse_value)

    check_result(rmse_value == 5.0, "RMSE calculation is incorrect.")

    print("RMSE calculation: PASSED")


def dry_run_model_creation() -> None:
    """Check regression model creation."""

    # The dry run should exercise the same candidate model types as the project.
    print("\n6. Testing model creation")
    print("-" * 40)

    models = create_models(random_state=42, forest_estimators=10)

    print("Models:", list(models.keys()))

    check_result(len(models) == 3, "Expected three regression models.")

    check_result("Linear Regression" in models, "Linear Regression is missing.")

    check_result("Decision Tree" in models, "Decision Tree is missing.")

    check_result("Random Forest" in models, "Random Forest is missing.")

    print("Model creation: PASSED")


def dry_run_single_pipeline(
    x_train: pd.DataFrame,
    x_validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
) -> None:
    """Check one preprocessing and model pipeline."""

    # Fit on the training partition and evaluate on different rows.
    print("\n7. Testing one complete pipeline")
    print("-" * 40)

    preprocessor = create_preprocessor(x_train)

    models = create_models(random_state=42, forest_estimators=10)

    linear_model = models["Linear Regression"]

    pipeline = build_pipeline(preprocessor=preprocessor, model=linear_model)

    pipeline.fit(x_train, y_train)

    metrics, predictions = evaluate_model(
        model=pipeline, x_data=x_validation, y_data=y_validation
    )

    print("Validation metrics:", metrics)

    check_result(
        len(predictions) == len(y_validation), "Prediction count is incorrect."
    )

    check_result("r2_score" in metrics, "R2 score is missing.")

    check_result("mae" in metrics, "MAE is missing.")

    check_result("mse" in metrics, "MSE is missing.")

    check_result("rmse" in metrics, "RMSE is missing.")

    print("Complete pipeline: PASSED")


def dry_run_model_comparison(
    x_train: pd.DataFrame,
    x_validation: pd.DataFrame,
    y_train: pd.Series,
    y_validation: pd.Series,
) -> None:
    """Check training and validation of all models."""

    # Compare the candidates on identical validation rows for a fair comparison.
    print("\n8. Testing model comparison")
    print("-" * 40)

    preprocessor = create_preprocessor(x_train)

    models = create_models(random_state=42, forest_estimators=10)

    trained_models, results = train_all_models(
        models=models,
        preprocessor=preprocessor,
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    check_result(len(trained_models) == 3, "Not all models were trained.")

    check_result(len(results) == 3, "Not all model results were created.")

    results_df = create_results_dataframe(
        results=results, sort_column="r2_score", ascending=False
    )

    print("\nValidation results:")
    print(results_df)

    best_model_name = get_best_model_name(
        results_df=results_df, metric_column="r2_score", higher_is_better=True
    )

    print("\nSelected model:", best_model_name)

    check_result(best_model_name in trained_models, "Selected model was not trained.")

    print("Model comparison: PASSED")


def dry_run_metrics() -> None:
    """Check regression metrics with known values."""

    # Metrics can be checked against known predictions without fitting a model.
    print("\n9. Testing known metrics")
    print("-" * 40)

    actual_values = pd.Series([10.0, 20.0, 30.0])

    predicted_values = [10.0, 20.0, 30.0]

    metrics = calculate_regression_metrics(
        actual_values=actual_values, predicted_values=predicted_values
    )

    print("Known-value metrics:", metrics)

    check_result(metrics["r2_score"] == 1.0, "Perfect predictions should have R2 = 1.")

    check_result(metrics["mae"] == 0.0, "Perfect predictions should have MAE = 0.")

    check_result(metrics["mse"] == 0.0, "Perfect predictions should have MSE = 0.")

    check_result(metrics["rmse"] == 0.0, "Perfect predictions should have RMSE = 0.")

    print("Metric calculation: PASSED")


def dry_run_prediction_dataframe() -> None:
    """Check creation of prediction output."""

    # The example uses one underprediction and one overprediction to check the sign of
    # the error.
    print("\n10. Testing prediction dataframe")
    print("-" * 40)

    x_test = pd.DataFrame({"year": [2023, 2024], "yield": [120, 140]})

    y_test = pd.Series([200.0, 300.0])

    predictions = [190.0, 310.0]

    prediction_df = create_prediction_dataframe(
        x_test=x_test,
        y_test=y_test,
        predictions=predictions,
        actual_column_name=("actual_production"),
        predicted_column_name=("predicted_production"),
        error_column_name=("prediction_error"),
    )

    print(prediction_df)

    check_result(
        prediction_df["prediction_error"].tolist() == [10.0, -10.0],
        "Prediction errors are incorrect.",
    )

    print("Prediction dataframe: PASSED")


def dry_run_final_test_result() -> None:
    """Check the final test result dataframe."""

    # Only the selected model belongs in the final test-result table.
    print("\n11. Testing final test result")
    print("-" * 40)

    metrics = {"r2_score": 0.90, "mae": 10.0, "mse": 150.0, "rmse": 12.2474487139}

    result_df = create_final_test_result(model_name="Random Forest", metrics=metrics)

    print(result_df)

    check_result(len(result_df) == 1, "Final result should contain one row.")

    check_result(
        bool(result_df.loc[0, "model_name"] == "Random Forest"),
        "Final model name is incorrect.",
    )

    print("Final test result: PASSED")


# Execute the controlled checks and report their results in the terminal.
def run_dry_run() -> None:
    """Run all machine-learning dry-run checks."""

    # This uses the dummy data only; it does not train or replace the bundled
    # production model.
    print("=" * 55)
    print("MACHINE LEARNING DRY RUN")
    print("=" * 55)

    dummy_data = create_dummy_data()

    print("\nDummy dataset rows:", len(dummy_data))

    x_data, y_data = dry_run_feature_selection(dummy_data)

    dry_run_column_types(x_data)

    x_train, x_validation, _, y_train, y_validation, _ = dry_run_data_split(
        x_data, y_data
    )

    dry_run_preprocessor(x_train)

    dry_run_rmse()

    dry_run_model_creation()

    dry_run_single_pipeline(
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    dry_run_model_comparison(
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    dry_run_metrics()

    dry_run_prediction_dataframe()

    dry_run_final_test_result()

    print("\n" + "=" * 55)
    print("ALL MACHINE LEARNING DRY-RUN TESTS PASSED")
    print("=" * 55)


# Start the controlled dry run when this script is executed directly.
def main() -> None:
    """Start the machine-learning dry run."""

    run_dry_run()


# Start the dry run when this file is run directly.
if __name__ == "__main__":
    main()
