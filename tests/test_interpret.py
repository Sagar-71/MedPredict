import numpy as np
import pandas as pd
import pytest

from src import config, data_ingestion, evaluate, interpret, train


@pytest.fixture(scope="module")
def train_test_split_sample():
    raw = data_ingestion.download_raw(save=False)
    cleaned = data_ingestion.apply_data_decisions(raw)
    train_df, test_df = data_ingestion.split_and_save(cleaned, save=False)
    X_train = train_df[config.FEATURE_COLUMNS]
    y_train = train_df[config.BINARY_TARGET_COLUMN]
    X_test = test_df[config.FEATURE_COLUMNS]
    y_test = test_df[config.BINARY_TARGET_COLUMN]
    return X_train, y_train, X_test, y_test


@pytest.fixture(scope="module")
def fitted_pipeline(train_test_split_sample):
    X_train, y_train, _, _ = train_test_split_sample
    return evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), {"clf__C": [1.0]}, X_train, y_train,
    )


def test_evaluate_on_test_set_returns_bounded_metrics(fitted_pipeline, train_test_split_sample):
    _, _, X_test, y_test = train_test_split_sample
    metrics = interpret.evaluate_on_test_set(fitted_pipeline, X_test, y_test)
    assert set(metrics) == {"roc_auc", "pr_auc", "brier"}
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier"] <= 0.25


def test_permutation_importance_covers_all_original_features(fitted_pipeline, train_test_split_sample):
    _, _, X_test, y_test = train_test_split_sample
    perm_df = interpret.compute_permutation_importance(fitted_pipeline, X_test, y_test, n_repeats=3)
    assert set(perm_df["feature"]) == set(config.FEATURE_COLUMNS)
    assert len(perm_df) == len(config.FEATURE_COLUMNS)


def test_shap_importance_grouped_back_to_original_columns(fitted_pipeline, train_test_split_sample):
    X_train, _, X_test, _ = train_test_split_sample
    importance_df, values_df = interpret.compute_shap_importance(fitted_pipeline, X_train, X_test)
    assert set(importance_df["feature"]) == set(config.FEATURE_COLUMNS)
    assert list(values_df.columns) == config.FEATURE_COLUMNS
    assert values_df.shape[0] == len(X_test)
    assert (importance_df["mean_abs_shap"] >= 0).all()


def test_coefficient_sign_check_chol_matches_after_zero_as_missing_fix(fitted_pipeline):
    # Regression test for the Phase 9 fix: chol had 172/918 rows with a fabricated
    # 0 (missing encoded as zero, not a real measurement), which pushed its
    # coefficient in the wrong direction. Fixed in apply_data_decisions() by
    # treating chol==0 as NaN; this asserts it stays fixed. See RESULTS.md.
    sign_df = interpret.check_coefficient_signs(fitted_pipeline)
    assert set(sign_df["feature"]) == set(interpret.EXPECTED_COEF_SIGN)
    chol_row = sign_df.set_index("feature").loc["chol"]
    assert chol_row["matches_expectation"]
