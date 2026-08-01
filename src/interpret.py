"""Phase 6: interpretability, and the first legitimate use of the held-out test set.

Permutation importance is computed directly on the 11 original clinical columns
(sklearn permutes each raw input column and re-scores the whole pipeline, so no
manual aggregation is needed). SHAP is computed on the post-preprocessing design
matrix (SHAP needs numeric input) and then the one-hot dummy columns belonging to
each nominal categorical (cp, restecg, slope) are summed back to their original
column -- for a linear model, only one dummy per group is active per row, so this
recovers exactly that feature's total contribution.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config, evaluate, train

# Textbook clinical-literature sign for the features with an unambiguous single
# coefficient (categoricals like cp/restecg/slope have multiple coefficients and no
# single "expected sign", so they're discussed narratively in RESULTS.md instead).
# +1 = higher value should INCREASE predicted disease risk, -1 = should decrease it.
# This is a prior to sanity-check against, not something used in any computation --
# a mismatch flags a coefficient worth investigating, not an automatic failure.
EXPECTED_COEF_SIGN = {
    "age": +1,       # older = higher risk
    "sex": +1,       # male (1) = higher risk
    "trestbps": +1,  # higher resting BP = higher risk (often a weak effect)
    "chol": +1,      # higher cholesterol = higher risk (standard Framingham factor)
    "fbs": +1,       # elevated fasting blood sugar = higher risk
    "thalach": -1,   # higher max heart rate achieved = LOWER risk (better fitness)
    "exang": +1,     # exercise-induced angina = higher risk
    "oldpeak": +1,   # more ST depression = higher risk
}


def check_coefficient_signs(pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    names = preprocessor.get_feature_names_out()
    coefs = clf.coef_[0]

    rows = []
    for name, coef in zip(names, coefs):
        original = name.split("__", 1)[1]
        if original in EXPECTED_COEF_SIGN:
            expected = EXPECTED_COEF_SIGN[original]
            actual = 1 if coef > 0 else -1
            rows.append({
                "feature": original, "coefficient": coef,
                "expected_sign": "+" if expected > 0 else "-",
                "actual_sign": "+" if actual > 0 else "-",
                "matches_expectation": actual == expected,
            })
    return pd.DataFrame(rows).sort_values("matches_expectation")


def evaluate_on_test_set(pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """First and only evaluation of the held-out test set. One point estimate each
    (no CV/folds here -- that's what the test set is for)."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
        "brier": brier_score_loss(y_test, proba),
    }


def compute_permutation_importance(pipeline, X_test: pd.DataFrame, y_test: pd.Series, n_repeats: int = 30) -> pd.DataFrame:
    result = permutation_importance(
        pipeline, X_test, y_test,
        scoring="roc_auc", n_repeats=n_repeats, random_state=config.RANDOM_SEED, n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


def _map_transformed_to_original(feature_names_out: list) -> dict:
    mapping = {}
    for name in feature_names_out:
        remainder = name.split("__", 1)[1]
        original = None
        for col in config.NOMINAL_CATEGORICAL_COLUMNS:
            if remainder == col or remainder.startswith(col + "_"):
                original = col
                break
        mapping[name] = original or remainder
    return mapping


def compute_shap_importance(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]

    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names_out = list(preprocessor.get_feature_names_out())

    masker = shap.maskers.Independent(X_train_t, max_samples=X_train_t.shape[0])
    explainer = shap.LinearExplainer(clf, masker)
    shap_values = explainer.shap_values(X_test_t)  # (n_test, n_transformed_features)

    name_to_original = _map_transformed_to_original(feature_names_out)
    shap_df = pd.DataFrame(shap_values, columns=feature_names_out)

    grouped = pd.DataFrame(index=shap_df.index)
    for original_col in config.FEATURE_COLUMNS:
        member_cols = [c for c, orig in name_to_original.items() if orig == original_col]
        grouped[original_col] = shap_df[member_cols].sum(axis=1)

    importance = (
        grouped.abs().mean().sort_values(ascending=False)
        .rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    )
    return importance, grouped


def plot_importance_bar(df: pd.DataFrame, value_col: str, title: str, save_path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ordered = df.sort_values(value_col)
    ax.barh(ordered["feature"], ordered[value_col])
    ax.set_xlabel(value_col)
    ax.set_title(title)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved {title} to {save_path}")


if __name__ == "__main__":
    X_train, y_train = train.load_train_data()
    test_df = pd.read_csv(config.TEST_CSV)
    X_test = test_df[config.FEATURE_COLUMNS]
    y_test = test_df[config.BINARY_TARGET_COLUMN]
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows (first real use of the test set)")

    best_pipeline = evaluate.select_final_hyperparameters(
        train.build_logreg_pipeline(), train.LOGREG_PARAM_GRID, X_train, y_train,
    )

    print("\n--- Held-out test set performance (single point estimate) ---")
    test_metrics = evaluate_on_test_set(best_pipeline, X_test, y_test)
    for k, v in test_metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n--- Permutation importance (held-out test set, 30 repeats, scoring=roc_auc) ---")
    perm_df = compute_permutation_importance(best_pipeline, X_test, y_test)
    print(perm_df.to_string(index=False))
    plot_importance_bar(
        perm_df, "importance_mean", "Permutation importance (test set, ROC AUC drop)",
        config.REPORTS_DIR / "permutation_importance.png",
    )

    print("\n--- SHAP (LinearExplainer, held-out test set, one-hot groups summed back to original columns) ---")
    shap_importance_df, shap_values_df = compute_shap_importance(best_pipeline, X_train, X_test)
    print(shap_importance_df.to_string(index=False))
    plot_importance_bar(
        shap_importance_df, "mean_abs_shap", "SHAP mean |value| (test set)",
        config.REPORTS_DIR / "shap_importance.png",
    )

    print("\n--- Clinical plausibility sanity check: coefficient direction ---")
    print(f"Top 5 by permutation importance: {list(perm_df.head(5)['feature'])}")
    print(f"Top 5 by SHAP: {list(shap_importance_df.head(5)['feature'])}")
    sign_check = check_coefficient_signs(best_pipeline)
    print("\nCoefficient sign vs. textbook clinical expectation "
          "(the sharper leakage/plausibility test -- a wrong-direction sign on a "
          "feature the model leans on is a stronger red flag than importance ranking alone):")
    print(sign_check.to_string(index=False))
    mismatches = sign_check[~sign_check["matches_expectation"]]
    if len(mismatches):
        print(f"\nFLAG: {len(mismatches)} feature(s) with coefficient sign opposite the "
              f"textbook clinical expectation: {list(mismatches['feature'])}. "
              f"See RESULTS.md for the per-feature discussion of why -- neither looks "
              f"like leakage, but both are real, named limitations.")
    else:
        print("\nAll unambiguous-sign features match textbook clinical expectation.")
