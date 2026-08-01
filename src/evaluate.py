"""Cross-validated metric computation and summarization with fold-level spread.

Phase 3 scope: ROC AUC, PR AUC, Brier score, each reported as mean plus an empirical
95% interval across outer CV folds -- not a single point estimate. Calibration curves
and threshold-based confusion matrices are added in later phases (5 and beyond) once
there's a chosen model and a stated clinical reason for the threshold.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, make_scorer
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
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
