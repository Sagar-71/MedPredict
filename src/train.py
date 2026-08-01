"""Phase 3 baseline (logistic regression) and Phase 4 comparison (+ random forest,
+ XGBoost). Every model goes through the same nested-CV structure (inner: grid
search, outer: repeated stratified k-fold) with the same seed, so the outer folds
are identical across models -- that's what makes the paired fold-level comparison
in evaluate.compare_models valid.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config, evaluate, preprocessing


def load_train_data() -> tuple[pd.DataFrame, pd.Series]:
    train_df = pd.read_csv(config.TRAIN_CSV)
    X = train_df[config.FEATURE_COLUMNS]
    y = train_df[config.BINARY_TARGET_COLUMN]
    return X, y


def build_logreg_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", preprocessing.build_preprocessor()),
        ("clf", LogisticRegression(max_iter=2000, random_state=config.RANDOM_SEED)),
    ])


def build_rf_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", preprocessing.build_preprocessor()),
        ("clf", RandomForestClassifier(random_state=config.RANDOM_SEED, n_jobs=1)),
    ])


def build_xgb_pipeline() -> Pipeline:
    return Pipeline([
        ("preprocess", preprocessing.build_preprocessor()),
        ("clf", XGBClassifier(
            random_state=config.RANDOM_SEED, n_jobs=1, eval_metric="logloss",
        )),
    ])


LOGREG_PARAM_GRID = {"clf__C": np.logspace(-3, 3, 13)}

# Kept modest deliberately: 734 training rows / ~18 columns post-encoding means large
# grids invite overfitting the inner-CV selection itself, not just the model.
RF_PARAM_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [3, 5, None],
    "clf__min_samples_leaf": [1, 3, 5],
}

XGB_PARAM_GRID = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [2, 3, 4],
    "clf__learning_rate": [0.01, 0.1],
}

MODEL_REGISTRY = {
    "logistic_regression": (build_logreg_pipeline, LOGREG_PARAM_GRID),
    "random_forest": (build_rf_pipeline, RF_PARAM_GRID),
    "xgboost": (build_xgb_pipeline, XGB_PARAM_GRID),
}


def run_baseline() -> pd.DataFrame:
    X, y = load_train_data()
    pipeline, param_grid = MODEL_REGISTRY["logistic_regression"]
    raw_scores = evaluate.run_nested_cv(pipeline(), param_grid, X, y)
    return evaluate.summarize_fold_scores(raw_scores)


def run_all_models() -> dict[str, dict[str, np.ndarray]]:
    X, y = load_train_data()
    print(f"Training data: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Outer CV: {config.OUTER_CV_SPLITS}-fold x {config.OUTER_CV_REPEATS} repeats "
          f"= {config.OUTER_CV_SPLITS * config.OUTER_CV_REPEATS} folds (identical across "
          f"models -- same seed, same y -- so fold-level comparison is paired)")

    results = {}
    for name, (build_fn, param_grid) in MODEL_REGISTRY.items():
        print(f"\nRunning nested CV for {name} "
              f"({np.prod([len(v) for v in param_grid.values()])} grid combos x "
              f"{config.INNER_CV_SPLITS} inner folds)...")
        raw_scores = evaluate.run_nested_cv(build_fn(), param_grid, X, y)
        results[name] = raw_scores
        summary = evaluate.summarize_fold_scores(raw_scores)
        print(summary.to_string())
    return results


if __name__ == "__main__":
    all_results = run_all_models()

    print("\n" + "=" * 90)
    print("MODEL COMPARISON (paired across identical outer folds)")
    print("=" * 90)
    comparison = evaluate.compare_models(all_results, baseline="logistic_regression")
    print(comparison.to_string())
