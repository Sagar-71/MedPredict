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
