import numpy as np
import pandas as pd
import pytest

from src import config, data_ingestion, evaluate, preprocessing, train


@pytest.fixture(scope="module")
def train_sample():
    raw = data_ingestion.download_raw(save=False)
    cleaned = data_ingestion.apply_data_decisions(raw)
    train_df, _ = data_ingestion.split_and_save(cleaned, save=False)
    X = train_df[config.FEATURE_COLUMNS]
    y = train_df[config.BINARY_TARGET_COLUMN]
    return X, y


def test_preprocessor_handles_missing_values_and_outputs_numeric(train_sample):
    X, y = train_sample
    preprocessor = preprocessing.build_preprocessor()
    transformed = preprocessor.fit_transform(X, y)
    assert not np.isnan(transformed).any(), "preprocessor left NaNs in its output"
    assert transformed.shape[0] == X.shape[0]


def test_pipeline_fits_and_predicts_valid_probabilities(train_sample):
    X, y = train_sample
    pipeline = train.build_logreg_pipeline()
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert proba.shape[0] == X.shape[0]
    assert np.all((proba >= 0) & (proba <= 1))


def test_nested_cv_runs_and_returns_bounded_metrics(train_sample):
    X, y = train_sample
    pipeline = train.build_logreg_pipeline()
    tiny_grid = {"clf__C": [0.1, 1.0]}
    raw_scores = evaluate.run_nested_cv(
        pipeline, tiny_grid, X, y, outer_splits=3, outer_repeats=1, inner_splits=3,
    )
    summary = evaluate.summarize_fold_scores(raw_scores)

    assert set(summary.index) == {"roc_auc", "pr_auc", "brier"}
    assert summary.loc["roc_auc", "n_folds"] == 3
    assert 0.5 <= summary.loc["roc_auc", "mean"] <= 1.0
    assert 0.0 <= summary.loc["brier", "mean"] <= 0.25


@pytest.mark.parametrize("model_name", ["random_forest", "xgboost"])
def test_rf_and_xgb_pipelines_fit_and_predict_valid_probabilities(train_sample, model_name):
    X, y = train_sample
    build_fn, _ = train.MODEL_REGISTRY[model_name]
    pipeline = build_fn()
    pipeline.fit(X, y)
    proba = pipeline.predict_proba(X)[:, 1]
    assert proba.shape[0] == X.shape[0]
    assert np.all((proba >= 0) & (proba <= 1))


def test_compare_models_is_paired_and_flags_significance(train_sample):
    X, y = train_sample
    outer_kwargs = dict(outer_splits=3, outer_repeats=1, inner_splits=3)

    logreg_scores = evaluate.run_nested_cv(
        train.build_logreg_pipeline(), {"clf__C": [0.1, 1.0]}, X, y, **outer_kwargs,
    )
    rf_scores = evaluate.run_nested_cv(
        train.build_rf_pipeline(), {"clf__n_estimators": [50, 100]}, X, y, **outer_kwargs,
    )

    comparison = evaluate.compare_models(
        {"logistic_regression": logreg_scores, "random_forest": rf_scores},
        baseline="logistic_regression",
    )

    assert ("random_forest", "roc_auc") in comparison.index
    assert {"mean_diff_vs_baseline", "wilcoxon_p", "better_than_baseline"} <= set(comparison.columns)
    assert comparison["wilcoxon_p"].between(0, 1).all()
