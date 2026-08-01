import numpy as np
import pandas as pd
import pytest

from src import data_ingestion, config, evaluate, train


@pytest.fixture(scope="module")
def train_sample():
    raw = data_ingestion.download_raw(save=False)
    cleaned = data_ingestion.apply_data_decisions(raw)
    train_df, _ = data_ingestion.split_and_save(cleaned, save=False)
    X = train_df[config.FEATURE_COLUMNS]
    y = train_df[config.BINARY_TARGET_COLUMN]
    return X, y


def test_select_final_hyperparameters_returns_fitted_pipeline(train_sample):
    X, y = train_sample
    best_pipeline = evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), {"clf__C": [0.1, 1.0]}, X, y,
    )
    proba = best_pipeline.predict_proba(X)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))


def test_calibration_analysis_is_paired_across_methods(train_sample):
    X, y = train_sample
    best_pipeline = evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), {"clf__C": [1.0]}, X, y,
    )

    # small CV budget for test speed
    original_splits = evaluate.CALIBRATION_CV_SPLITS
    evaluate.CALIBRATION_CV_SPLITS = 3
    try:
        results = evaluate.run_calibration_analysis(best_pipeline, X, y)
    finally:
        evaluate.CALIBRATION_CV_SPLITS = original_splits

    assert set(results.keys()) == {"raw", "platt_sigmoid", "isotonic"}
    for name, result in results.items():
        assert result["oof_proba"].shape[0] == len(X)
        assert np.all((result["oof_proba"] >= 0) & (result["oof_proba"] <= 1))
        assert result["fold_brier"].shape[0] == 3


def test_plot_calibration_curves_writes_file(tmp_path, train_sample):
    X, y = train_sample
    best_pipeline = evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), {"clf__C": [1.0]}, X, y,
    )
    original_splits = evaluate.CALIBRATION_CV_SPLITS
    evaluate.CALIBRATION_CV_SPLITS = 3
    try:
        results = evaluate.run_calibration_analysis(best_pipeline, X, y)
    finally:
        evaluate.CALIBRATION_CV_SPLITS = original_splits

    out_path = tmp_path / "calibration_curve.png"
    evaluate.plot_calibration_curves(y, results, out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 0
