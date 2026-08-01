"""Cross-validated metric computation and summarization with fold-level spread.

Phase 3/4: ROC AUC, PR AUC, Brier score via nested CV, mean plus an empirical 95%
interval across outer folds -- not a single point estimate -- plus paired model
comparison. Phase 5: calibration curves and Brier score before/after Platt scaling
and isotonic regression. Threshold-based confusion matrices are for a later phase,
once there's a stated clinical reason for the threshold.
"""

import matplotlib

matplotlib.use("Agg")  # headless-safe: no display needed to render and save PNGs

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)

from src import config

BRIER_SCORER = make_scorer(brier_score_loss, response_method="predict_proba", greater_is_better=False)

CV_SCORING = {**config.CV_SCORING, "neg_brier": BRIER_SCORER}


def build_nested_cv_search(pipeline, param_grid: dict, inner_splits: int = None) -> GridSearchCV:
    """Inner loop: hyperparameter search, refit on each outer training fold."""
    inner_cv = StratifiedKFold(
        n_splits=inner_splits or config.INNER_CV_SPLITS,
        shuffle=True,
        random_state=config.RANDOM_SEED,
    )
    return GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=1,
        refit=True,
    )


def run_nested_cv(
    pipeline, param_grid: dict, X: pd.DataFrame, y: pd.Series,
    outer_splits: int = None, outer_repeats: int = None, inner_splits: int = None,
) -> dict:
    """Outer loop: repeated stratified k-fold performance estimation of the inner search.

    outer_splits/outer_repeats/inner_splits default to config's production settings;
    tests pass small values to exercise this code cheaply without running the full
    50-fold nested search.
    """
    search = build_nested_cv_search(pipeline, param_grid, inner_splits=inner_splits)
    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_splits or config.OUTER_CV_SPLITS,
        n_repeats=outer_repeats or config.OUTER_CV_REPEATS,
        random_state=config.RANDOM_SEED,
    )
    cv_results = cross_validate(
        search, X, y, cv=outer_cv, scoring=CV_SCORING, n_jobs=-1, return_estimator=False,
    )
    return {
        "roc_auc": cv_results["test_roc_auc"],
        "pr_auc": cv_results["test_pr_auc"],
        "brier": -cv_results["test_neg_brier"],  # flip back to a positive loss
    }


def summarize_fold_scores(raw_scores: dict) -> pd.DataFrame:
    """Mean, std, and an empirical 95% interval (2.5th/97.5th percentile) per metric.

    The percentile interval doesn't assume normality, which matters here since we
    only have ~50 outer folds. Caveat worth keeping in mind: repeated-CV folds share
    underlying rows across repeats, so they aren't fully independent samples -- treat
    this as a descriptive spread, not a textbook-calibrated confidence interval.
    """
    rows = []
    for metric, scores in raw_scores.items():
        scores = np.asarray(scores)
        rows.append({
            "metric": metric,
            "mean": scores.mean(),
            "std": scores.std(ddof=1),
            "ci_low_2.5pct": np.percentile(scores, 2.5),
            "ci_high_97.5pct": np.percentile(scores, 97.5),
            "n_folds": len(scores),
        })
    return pd.DataFrame(rows).set_index("metric")


def compare_models(results_by_model: dict, baseline: str, alpha: float = 0.05) -> pd.DataFrame:
    """Paired comparison of each model against `baseline` on identical outer folds.

    Because every model in results_by_model was scored with the same seeded
    RepeatedStratifiedKFold on the same y, fold i means the same held-out rows for
    every model -- so per-fold score differences are a valid paired sample, not an
    independent one. Wilcoxon signed-rank test (not a paired t-test) is used since
    CV fold scores aren't guaranteed normal and this is the standard recommendation
    for comparing classifiers across folds (Demsar, 2006).

    A Bonferroni-corrected threshold is also reported alongside the raw p-value,
    since we run (n_models - 1) x n_metrics tests here.
    """
    metrics = list(next(iter(results_by_model.values())).keys())
    other_models = [m for m in results_by_model if m != baseline]
    n_comparisons = len(other_models) * len(metrics)
    corrected_alpha = alpha / n_comparisons if n_comparisons else alpha

    rows = []
    for model in other_models:
        for metric in metrics:
            base_scores = np.asarray(results_by_model[baseline][metric])
            model_scores = np.asarray(results_by_model[model][metric])
            mean_diff = model_scores.mean() - base_scores.mean()
            # brier is a loss (lower is better); flip sign so "positive diff = better" for all metrics
            better_diff = -mean_diff if metric == "brier" else mean_diff
            try:
                stat, p_value = stats.wilcoxon(model_scores, base_scores)
            except ValueError:
                # all differences are zero
                stat, p_value = np.nan, 1.0
            rows.append({
                "model": model,
                "metric": metric,
                "mean_diff_vs_baseline": mean_diff,
                "better_than_baseline": better_diff > 0,
                "wilcoxon_p": p_value,
                "significant_raw (p<0.05)": p_value < alpha,
                f"significant_bonferroni (p<{corrected_alpha:.4f})": p_value < corrected_alpha,
            })
    return pd.DataFrame(rows).set_index(["model", "metric"])


# --- Phase 5: calibration ---
#
# "Before" and "after" are compared on identical out-of-fold predictions: a single
# (non-repeated) StratifiedKFold is used because cross_val_predict requires each row
# be predicted exactly once, which repeated CV can't give (a row lands in multiple
# test folds across repeats). All three variants (raw, Platt/sigmoid, isotonic) reuse
# the same fold assignments, so the per-fold Brier comparison below is paired, same
# logic as compare_models() above.

CALIBRATION_CV_SPLITS = 10
CALIBRATION_METHODS = {"raw": None, "platt_sigmoid": "sigmoid", "isotonic": "isotonic"}


def select_final_hyperparameters(pipeline, param_grid: dict, X: pd.DataFrame, y: pd.Series):
    """Fix one set of hyperparameters using the full training set (test set is a
    separate file, untouched -- no leakage). This is 'the' model that calibration,
    interpretability, and the API will use downstream; distinct from the per-fold
    hyperparameter search in run_nested_cv(), which is for *estimating performance*,
    not for producing a single deployable estimator.
    """
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=config.INNER_CV_SPLITS, shuffle=True, random_state=config.RANDOM_SEED),
        n_jobs=-1,
        refit=True,
    )
    search.fit(X, y)
    print(f"Final hyperparameters (selected on full {len(X)}-row training set): {search.best_params_}")
    return search.best_estimator_


def _per_fold_brier(y: pd.Series, oof_proba: np.ndarray, cv, X: pd.DataFrame) -> np.ndarray:
    y_arr = np.asarray(y)
    return np.array([
        brier_score_loss(y_arr[test_idx], oof_proba[test_idx])
        for _, test_idx in cv.split(X, y)
    ])


def run_calibration_analysis(best_pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    """Out-of-fold probabilities and per-fold Brier score for raw / Platt / isotonic.

    cross_val_predict clones+refits the estimator per fold internally, so passing
    an already-fit `best_pipeline` as the template is safe -- its fitted state is
    discarded, only its hyperparameters are reused.
    """
    cv = StratifiedKFold(n_splits=CALIBRATION_CV_SPLITS, shuffle=True, random_state=config.RANDOM_SEED)

    results = {}
    for name, method in CALIBRATION_METHODS.items():
        estimator = best_pipeline if method is None else CalibratedClassifierCV(
            best_pipeline, method=method, cv=5,
        )
        oof_proba = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        fold_brier = _per_fold_brier(y, oof_proba, cv, X)
        results[name] = {"oof_proba": oof_proba, "fold_brier": fold_brier}
        print(f"{name}: Brier = {fold_brier.mean():.4f} +/- {fold_brier.std(ddof=1):.4f} "
              f"(mean +/- std across {CALIBRATION_CV_SPLITS} folds)")
    return results


def plot_calibration_curves(y: pd.Series, calibration_results: dict, save_path) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")

    for name, result in calibration_results.items():
        frac_pos, mean_pred = calibration_curve(y, result["oof_proba"], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration curve (10-fold out-of-fold predictions, training set)")
    ax.legend()
    fig.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved calibration curve to {save_path}")


if __name__ == "__main__":
    from src import train  # deferred: train.py imports this module at its own top level

    X, y = train.load_train_data()
    best_pipeline = select_final_hyperparameters(
        train.build_logreg_pipeline(), train.LOGREG_PARAM_GRID, X, y,
    )

    print(f"\nCalibration analysis ({CALIBRATION_CV_SPLITS}-fold out-of-fold, "
          f"paired across raw/Platt/isotonic):")
    calibration_results = run_calibration_analysis(best_pipeline, X, y)

    plot_calibration_curves(y, calibration_results, config.REPORTS_DIR / "calibration_curve.png")

    print("\nBrier score summary:")
    summary = pd.DataFrame({
        name: {"mean": r["fold_brier"].mean(), "std": r["fold_brier"].std(ddof=1)}
        for name, r in calibration_results.items()
    }).T
    print(summary.to_string())
