"""Phase 3: logistic regression baseline. Nested CV (inner: C search via GridSearchCV,
outer: repeated stratified k-fold performance estimate) so this baseline gets the same
tuning budget as the models in Phase 4 that have to beat it.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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


LOGREG_PARAM_GRID = {"clf__C": np.logspace(-3, 3, 13)}


def run_baseline() -> pd.DataFrame:
    X, y = load_train_data()
    print(f"Training data: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Outer CV: {config.OUTER_CV_SPLITS}-fold x {config.OUTER_CV_REPEATS} repeats "
          f"= {config.OUTER_CV_SPLITS * config.OUTER_CV_REPEATS} folds")
    print(f"Inner CV: {config.INNER_CV_SPLITS}-fold grid search over "
          f"C in {LOGREG_PARAM_GRID['clf__C'].round(4).tolist()}")

    pipeline = build_logreg_pipeline()
    raw_scores = evaluate.run_nested_cv(pipeline, LOGREG_PARAM_GRID, X, y)
    summary = evaluate.summarize_fold_scores(raw_scores)
    return summary


if __name__ == "__main__":
    summary = run_baseline()
    print("\nBaseline logistic regression -- nested CV results:")
    print(summary.to_string())
