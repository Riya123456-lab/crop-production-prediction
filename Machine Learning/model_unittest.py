"""
model_building_unittest.py

Unit and edge-case tests for model_building.py.
"""

from pathlib import Path

import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from model_building import (
    build_pipeline,
    calculate_regression_metrics,
    calculate_rmse,
    create_final_test_result,
    create_models,
    create_output_folders,
    create_prediction_dataframe,
    create_preprocessor,
    create_results_dataframe,
    create_safe_file_name,
    evaluate_model,
    get_best_model_name,
    get_column_types,
    get_feature_columns,
    get_target_column,
    load_cleaned_data,
    retrain_selected_model,
    save_dataframe,
    save_model_results,
    save_predictions,
    save_trained_model,
    split_features_target,
    split_train_validation_test,
    train_all_models,
    train_single_model,
)


@pytest.fixture
def crop_data() -> pd.DataFrame:
    """Create reusable dummy crop data."""

    # Keep a repeatable set of regions, crops and years so the split and encoding
    # tests share known inputs.
    data = pd.DataFrame(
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

    data["productivity_ratio"] = data["production"] / data["area_harvested"]

    return data


@pytest.fixture
def feature_target_data(crop_data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Create reusable features and target."""

    # Reuse the same feature-target pair for tests that are about splitting or fitting
    # rather than feature selection.
    feature_columns = get_feature_columns(
        dataframe=crop_data,
        target_column="production",
        excluded_columns=["productivity_ratio"],
    )

    return split_features_target(
        dataframe=crop_data, feature_columns=feature_columns, target_column="production"
    )


# Read a temporary cleaned CSV to check the data loader.
def test_load_cleaned_data(tmp_path: Path, crop_data: pd.DataFrame) -> None:
    """Check that a CSV dataset loads correctly."""

    file_path = tmp_path / "crop_data.csv"

    crop_data.to_csv(file_path, index=False)

    loaded_data = load_cleaned_data(file_path)

    assert len(loaded_data) == len(crop_data)

    assert list(loaded_data.columns) == list(crop_data.columns)


def test_load_missing_file(tmp_path: Path) -> None:
    """Check that a missing CSV raises an error."""

    missing_file = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_cleaned_data(missing_file)


def test_create_output_folders(tmp_path: Path) -> None:
    """Check that output folders are created."""

    first_folder = tmp_path / "results"
    second_folder = tmp_path / "models"

    create_output_folders([first_folder, second_folder])

    assert first_folder.exists()
    assert second_folder.exists()


def test_get_target_column(crop_data: pd.DataFrame) -> None:
    """Check that a valid target is returned."""

    result = get_target_column(dataframe=crop_data, target_column="production")

    assert result == "production"


def test_missing_target_column(crop_data: pd.DataFrame) -> None:
    """Check that a missing target raises an error."""

    with pytest.raises(ValueError):
        get_target_column(dataframe=crop_data, target_column="missing_target")


def test_get_feature_columns(crop_data: pd.DataFrame) -> None:
    """Check normal model feature selection."""

    features = get_feature_columns(
        dataframe=crop_data,
        target_column="production",
        excluded_columns=["productivity_ratio"],
    )

    assert "area" in features
    assert "item" in features
    assert "year" in features
    assert "area_harvested" in features
    assert "yield" in features


def test_target_not_in_features(crop_data: pd.DataFrame) -> None:
    """Check that the target is not a feature."""

    # A model must not receive the production value it is supposed to predict.
    features = get_feature_columns(
        dataframe=crop_data,
        target_column="production",
        excluded_columns=["productivity_ratio"],
    )

    assert "production" not in features


def test_productivity_ratio_not_in_features(crop_data: pd.DataFrame) -> None:
    """Check that the target-derived ratio is excluded."""

    # The ratio is derived from production and would leak information about the
    # target.
    features = get_feature_columns(
        dataframe=crop_data,
        target_column="production",
        excluded_columns=["productivity_ratio"],
    )

    assert "productivity_ratio" not in features


def test_features_without_excluded_columns(crop_data: pd.DataFrame) -> None:
    """Check feature selection without exclusions."""

    features = get_feature_columns(dataframe=crop_data, target_column="production")

    assert "production" not in features

    assert "productivity_ratio" in features


def test_feature_selection_missing_target(crop_data: pd.DataFrame) -> None:
    """Check missing target validation."""

    with pytest.raises(ValueError):
        get_feature_columns(dataframe=crop_data, target_column="missing_target")


def test_no_feature_columns() -> None:
    """Check that an empty feature list raises an error."""

    data = pd.DataFrame({"production": [100, 200]})

    with pytest.raises(ValueError):
        get_feature_columns(dataframe=data, target_column="production")


def test_split_features_target(crop_data: pd.DataFrame) -> None:
    """Check feature and target separation."""

    features = ["area", "item", "year"]

    x_data, y_data = split_features_target(
        dataframe=crop_data, feature_columns=features, target_column="production"
    )

    assert list(x_data.columns) == features

    assert y_data.name == "production"

    assert len(x_data) == len(y_data)


def test_split_missing_feature(crop_data: pd.DataFrame) -> None:
    """Check that missing features raise an error."""

    with pytest.raises(ValueError):
        split_features_target(
            dataframe=crop_data,
            feature_columns=["area", "missing_feature"],
            target_column="production",
        )


def test_split_missing_target(crop_data: pd.DataFrame) -> None:
    """Check missing target during feature splitting."""

    with pytest.raises(ValueError):
        split_features_target(
            dataframe=crop_data,
            feature_columns=["area"],
            target_column="missing_target",
        )


def test_get_column_types(crop_data: pd.DataFrame) -> None:
    """Check numeric and categorical column detection."""

    numeric_columns, text_columns = get_column_types(crop_data)

    assert "year" in numeric_columns
    assert "area_harvested" in numeric_columns
    assert "yield" in numeric_columns

    assert "area" in text_columns
    assert "item" in text_columns


def test_create_preprocessor(feature_target_data) -> None:
    """Check that preprocessing is created."""

    x_data, _ = feature_target_data

    preprocessor = create_preprocessor(x_data)

    assert isinstance(preprocessor, ColumnTransformer)


def test_numeric_only_preprocessor() -> None:
    """Check preprocessing with only numeric data."""

    data = pd.DataFrame({"year": [2020, 2021, 2022], "yield": [100.0, 110.0, 120.0]})

    preprocessor = create_preprocessor(data)

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 3


def test_text_only_preprocessor() -> None:
    """Check preprocessing with only text data."""

    data = pd.DataFrame({"area": ["A", "B", "C"], "item": ["Rice", "Wheat", "Rice"]})

    preprocessor = create_preprocessor(data)

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 3


def test_preprocessor_no_supported_columns() -> None:
    """Check preprocessing with no usable columns."""

    data = pd.DataFrame()

    with pytest.raises(ValueError):
        create_preprocessor(data)


def test_numeric_missing_values_are_imputed() -> None:
    """Check numeric missing-value imputation."""

    # Introduce missing numeric inputs to check that preprocessing handles them before
    # estimation.
    data = pd.DataFrame({"year": [2020.0, None, 2022.0], "yield": [100.0, 110.0, None]})

    preprocessor = create_preprocessor(data)

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 3

    assert not pd.isna(transformed_data).any()


def test_text_missing_values_are_imputed() -> None:
    """Check categorical missing-value imputation."""

    # Missing labels should be handled by the categorical preprocessing step.
    data = pd.DataFrame(
        {"area": ["A", None, "B", "A"], "item": ["Rice", "Wheat", None, "Rice"]}
    )

    preprocessor = create_preprocessor(data)

    transformed_data = preprocessor.fit_transform(data)

    assert transformed_data.shape[0] == 4


def test_unseen_category_is_handled() -> None:
    """Check that unseen categories do not cause errors."""

    # A new category can appear at prediction time. Encoding it must not crash the
    # trained pipeline.
    training_data = pd.DataFrame({"area": ["A", "B", "A"], "yield": [100, 110, 120]})

    test_data = pd.DataFrame({"area": ["New Region"], "yield": [130]})

    preprocessor = create_preprocessor(training_data)

    preprocessor.fit(training_data)

    transformed_data = preprocessor.transform(test_data)

    assert transformed_data.shape[0] == 1


def test_create_models() -> None:
    """Check creation of all regression models."""

    models = create_models(random_state=42, forest_estimators=10)

    assert len(models) == 3

    assert "Linear Regression" in models
    assert "Decision Tree" in models
    assert "Random Forest" in models


def test_invalid_forest_estimators() -> None:
    """Check invalid Random Forest estimator count."""

    with pytest.raises(ValueError):
        create_models(forest_estimators=0)


def test_negative_forest_estimators() -> None:
    """Check negative Random Forest estimator count."""

    with pytest.raises(ValueError):
        create_models(forest_estimators=-5)


def test_train_validation_test_split(feature_target_data) -> None:
    """Check the three-way dataset split."""

    x_data, y_data = feature_target_data

    x_train, x_validation, x_test, y_train, y_validation, y_test = (
        split_train_validation_test(
            x_data=x_data,
            y_data=y_data,
            test_size=0.20,
            validation_size=0.20,
            random_state=42,
        )
    )

    total_rows = len(x_train) + len(x_validation) + len(x_test)

    assert total_rows == len(x_data)

    assert len(x_train) == len(y_train)

    assert len(x_validation) == len(y_validation)

    assert len(x_test) == len(y_test)


def test_split_is_reproducible(feature_target_data) -> None:
    """Check that random_state gives the same split."""

    # The same random seed should reproduce the partitions, making model comparisons
    # repeatable.
    x_data, y_data = feature_target_data

    first_split = split_train_validation_test(
        x_data=x_data, y_data=y_data, random_state=42
    )

    second_split = split_train_validation_test(
        x_data=x_data, y_data=y_data, random_state=42
    )

    assert list(first_split[2].index) == list(second_split[2].index)


def test_split_different_lengths() -> None:
    """Check mismatched X and y row counts."""

    x_data = pd.DataFrame({"value": [1, 2, 3, 4]})

    y_data = pd.Series([1, 2, 3])

    with pytest.raises(ValueError):
        split_train_validation_test(x_data=x_data, y_data=y_data)


def test_split_too_few_rows() -> None:
    """Check a dataset with too few rows."""

    # There must be enough observations for distinct training, validation and test
    # partitions.
    x_data = pd.DataFrame({"value": [1, 2]})

    y_data = pd.Series([10, 20])

    with pytest.raises(ValueError):
        split_train_validation_test(x_data=x_data, y_data=y_data)


def test_zero_test_size(feature_target_data) -> None:
    """Check zero test size."""

    x_data, y_data = feature_target_data

    with pytest.raises(ValueError):
        split_train_validation_test(x_data=x_data, y_data=y_data, test_size=0)


def test_test_size_above_one(feature_target_data) -> None:
    """Check test size above one."""

    x_data, y_data = feature_target_data

    with pytest.raises(ValueError):
        split_train_validation_test(x_data=x_data, y_data=y_data, test_size=1.2)


def test_invalid_validation_size(feature_target_data) -> None:
    """Check invalid validation size."""

    # Reject a split ratio outside the valid range before calling the training
    # routine.
    x_data, y_data = feature_target_data

    with pytest.raises(ValueError):
        split_train_validation_test(x_data=x_data, y_data=y_data, validation_size=0)


def test_split_sizes_too_large(feature_target_data) -> None:
    """Check combined split sizes of one or more."""

    x_data, y_data = feature_target_data

    with pytest.raises(ValueError):
        split_train_validation_test(
            x_data=x_data, y_data=y_data, test_size=0.60, validation_size=0.50
        )


def test_build_pipeline(feature_target_data) -> None:
    """Check creation of a full ML pipeline."""

    x_data, _ = feature_target_data

    preprocessor = create_preprocessor(x_data)

    models = create_models(forest_estimators=10)

    pipeline = build_pipeline(
        preprocessor=preprocessor, model=models["Linear Regression"]
    )

    assert isinstance(pipeline, Pipeline)

    assert "preprocessor" in (pipeline.named_steps)

    assert "model" in (pipeline.named_steps)


def test_calculate_rmse() -> None:
    """Check a known RMSE calculation."""

    result = calculate_rmse(25.0)

    assert result == 5.0


def test_zero_rmse() -> None:
    """Check RMSE when MSE is zero."""

    assert calculate_rmse(0.0) == 0.0


def test_negative_mse() -> None:
    """Check that negative MSE raises an error."""

    with pytest.raises(ValueError):
        calculate_rmse(-1.0)


def test_perfect_regression_metrics() -> None:
    """Check metrics for perfect predictions."""

    # Identical predicted and actual values should give zero error and an R-squared
    # score of one.
    actual = pd.Series([10.0, 20.0, 30.0])

    predicted = [10.0, 20.0, 30.0]

    metrics = calculate_regression_metrics(
        actual_values=actual, predicted_values=predicted
    )

    assert metrics["r2_score"] == 1.0
    assert metrics["mae"] == 0.0
    assert metrics["mse"] == 0.0
    assert metrics["rmse"] == 0.0


def test_evaluate_model(feature_target_data) -> None:
    """Check evaluation of a trained model."""

    x_data, y_data = feature_target_data

    x_train, x_validation, _, y_train, y_validation, _ = split_train_validation_test(
        x_data=x_data, y_data=y_data, random_state=42
    )

    preprocessor = create_preprocessor(x_train)

    models = create_models(forest_estimators=10)

    pipeline = build_pipeline(
        preprocessor=preprocessor, model=models["Linear Regression"]
    )

    pipeline.fit(x_train, y_train)

    metrics, predictions = evaluate_model(
        model=pipeline, x_data=x_validation, y_data=y_validation
    )

    assert "r2_score" in metrics
    assert "mae" in metrics
    assert "mse" in metrics
    assert "rmse" in metrics

    assert len(predictions) == len(y_validation)


def test_train_single_model(feature_target_data) -> None:
    """Check training of one regression model."""

    x_data, y_data = feature_target_data

    x_train, x_validation, _, y_train, y_validation, _ = split_train_validation_test(
        x_data=x_data, y_data=y_data
    )

    preprocessor = create_preprocessor(x_train)

    models = create_models(forest_estimators=10)

    pipeline, result, predictions = train_single_model(
        model_name="Linear Regression",
        model=models["Linear Regression"],
        preprocessor=preprocessor,
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    assert isinstance(pipeline, Pipeline)

    assert result["model_name"] == ("Linear Regression")

    assert len(predictions) == len(y_validation)


def test_train_all_models(feature_target_data) -> None:
    """Check training of all regression models."""

    x_data, y_data = feature_target_data

    x_train, x_validation, _, y_train, y_validation, _ = split_train_validation_test(
        x_data=x_data, y_data=y_data
    )

    preprocessor = create_preprocessor(x_train)

    models = create_models(forest_estimators=5)

    trained_models, results = train_all_models(
        models=models,
        preprocessor=preprocessor,
        x_train=x_train,
        x_validation=x_validation,
        y_train=y_train,
        y_validation=y_validation,
    )

    assert len(trained_models) == 3
    assert len(results) == 3


def test_create_results_dataframe() -> None:
    """Check creation and sorting of model results."""

    results: list[dict[str, float | str]] = [
        {
            "model_name": "Model A",
            "r2_score": 0.50,
            "mae": 10.0,
            "mse": 100.0,
            "rmse": 10.0,
        },
        {
            "model_name": "Model B",
            "r2_score": 0.90,
            "mae": 5.0,
            "mse": 25.0,
            "rmse": 5.0,
        },
    ]

    results_df = create_results_dataframe(
        results=results, sort_column="r2_score", ascending=False
    )

    assert results_df.loc[0, "model_name"] == "Model B"


def test_empty_results_dataframe() -> None:
    """Check empty model results."""

    with pytest.raises(ValueError):
        create_results_dataframe(results=[])


def test_invalid_results_sort_column() -> None:
    """Check an invalid result sorting column."""

    results: list[dict[str, float | str]] = [{"model_name": "Model A", "r2_score": 0.5}]

    with pytest.raises(ValueError):
        create_results_dataframe(results=results, sort_column="missing_metric")


def test_get_best_model_name() -> None:
    """Check model selection using highest R2."""

    results_df = pd.DataFrame(
        {"model_name": ["Model A", "Model B"], "r2_score": [0.50, 0.90]}
    )

    model_name = get_best_model_name(
        results_df=results_df, metric_column="r2_score", higher_is_better=True
    )

    assert model_name == "Model B"


def test_get_best_model_lower_is_better() -> None:
    """Check model selection using lowest error."""

    # Error metrics are minimized, unlike R-squared, so test the opposite ranking
    # direction.
    results_df = pd.DataFrame(
        {"model_name": ["Model A", "Model B"], "mae": [5.0, 10.0]}
    )

    model_name = get_best_model_name(
        results_df=results_df, metric_column="mae", higher_is_better=False
    )

    assert model_name == "Model A"


def test_best_model_empty_results() -> None:
    """Check model selection with empty results."""

    with pytest.raises(ValueError):
        get_best_model_name(results_df=pd.DataFrame())


def test_best_model_missing_metric() -> None:
    """Check selection with a missing metric."""

    results_df = pd.DataFrame({"model_name": ["Model A"], "mae": [10.0]})

    with pytest.raises(ValueError):
        get_best_model_name(results_df=results_df, metric_column="r2_score")


def test_best_model_missing_name_column() -> None:
    """Check selection without model names."""

    results_df = pd.DataFrame({"r2_score": [0.8, 0.9]})

    with pytest.raises(ValueError):
        get_best_model_name(results_df=results_df, metric_column="r2_score")


def test_retrain_selected_model(feature_target_data) -> None:
    """Check retraining on development data."""

    # Test the final fitting step independently of comparing the candidate models.
    x_data, y_data = feature_target_data

    models = create_models(forest_estimators=5)

    final_model = retrain_selected_model(
        model=models["Decision Tree"],
        x_train_validation=x_data,
        y_train_validation=y_data,
    )

    assert isinstance(final_model, Pipeline)

    predictions = final_model.predict(x_data.head(2))

    assert len(predictions) == 2


def test_create_final_test_result() -> None:
    """Check final test-result creation."""

    metrics = {"r2_score": 0.90, "mae": 5.0, "mse": 25.0, "rmse": 5.0}

    result = create_final_test_result(model_name="Random Forest", metrics=metrics)

    assert len(result) == 1

    assert result.loc[0, "model_name"] == "Random Forest"

    assert result.loc[0, "r2_score"] == 0.90


def test_save_dataframe(tmp_path: Path) -> None:
    """Check dataframe saving."""

    data = pd.DataFrame({"value": [1, 2, 3]})

    output_path = save_dataframe(
        dataframe=data, output_folder=tmp_path, file_name="test.csv"
    )

    assert output_path.exists()

    loaded_data = pd.read_csv(output_path)

    assert len(loaded_data) == 3


def test_save_model_results(tmp_path: Path) -> None:
    """Check saving model comparison results."""

    results = pd.DataFrame({"model_name": ["Model A"], "r2_score": [0.90]})

    output_path = save_model_results(
        results_df=results, output_folder=tmp_path, file_name="results.csv"
    )

    assert output_path.exists()


def test_create_prediction_dataframe() -> None:
    """Check creation of prediction results."""

    x_test = pd.DataFrame({"year": [2023, 2024]})

    y_test = pd.Series([200.0, 300.0])

    predictions = [190.0, 310.0]

    result = create_prediction_dataframe(
        x_test=x_test,
        y_test=y_test,
        predictions=predictions,
        actual_column_name="actual",
        predicted_column_name="predicted",
        error_column_name="error",
    )

    assert result["error"].tolist() == [10.0, -10.0]


def test_prediction_dataframe_wrong_y_length() -> None:
    """Check mismatched test and target lengths."""

    x_test = pd.DataFrame({"year": [2023, 2024]})

    y_test = pd.Series([200.0])

    predictions = [190.0, 310.0]

    with pytest.raises(ValueError):
        create_prediction_dataframe(
            x_test=x_test, y_test=y_test, predictions=predictions
        )


def test_prediction_dataframe_wrong_prediction_length() -> None:
    """Check incorrect prediction count."""

    # Every feature row needs one prediction; a size mismatch must not silently shift
    # observations.
    x_test = pd.DataFrame({"year": [2023, 2024]})

    y_test = pd.Series([200.0, 300.0])

    predictions = [190.0]

    with pytest.raises(ValueError):
        create_prediction_dataframe(
            x_test=x_test, y_test=y_test, predictions=predictions
        )


def test_save_predictions(tmp_path: Path) -> None:
    """Check saving prediction results."""

    prediction_data = pd.DataFrame({"actual": [100, 200], "predicted": [110, 190]})

    output_path = save_predictions(
        prediction_df=prediction_data,
        output_folder=tmp_path,
        file_name="predictions.csv",
    )

    assert output_path.exists()


def test_create_safe_file_name() -> None:
    """Check conversion to a safe file name."""

    result = create_safe_file_name("Random Forest")

    assert result == "random_forest"


def test_safe_file_name_with_spaces() -> None:
    """Check removal of outside spaces."""

    result = create_safe_file_name("  Linear Regression  ")

    assert result == "linear_regression"


def test_save_trained_model(tmp_path: Path, feature_target_data) -> None:
    """Check saving a fitted model pipeline."""

    x_data, y_data = feature_target_data

    models = create_models(forest_estimators=5)

    model = retrain_selected_model(
        model=models["Decision Tree"],
        x_train_validation=x_data,
        y_train_validation=y_data,
    )

    model_path = save_trained_model(
        model=model, model_name="Decision Tree", model_folder=tmp_path
    )

    assert model_path.exists()

    assert model_path.name == ("decision_tree_model.pkl")


def test_original_data_not_changed(feature_target_data) -> None:
    """Check that preprocessing does not modify original data."""

    # Training helpers should leave the caller's feature and target data available for
    # later checks.
    x_data, _ = feature_target_data

    original_data = x_data.copy(deep=True)

    preprocessor = create_preprocessor(x_data)

    preprocessor.fit_transform(x_data)

    pd.testing.assert_frame_equal(x_data, original_data)
