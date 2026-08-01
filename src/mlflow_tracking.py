"""Phase 7: log every model run to MLflow -- params, per-fold metrics, and the
fitted pipeline artifact. Tracking store is a local sqlite DB (see config.py for why
not the plain filesystem store), gitignored and regenerable by re-running this script,
same as every other build artifact in reports/.
"""

import mlflow
import mlflow.sklearn
import pandas as pd

from src import config, evaluate, interpret, train

# skops' default trusted-type allowlist only covers plain sklearn/numpy internals.
# numpy.dtype shows up in any fitted ColumnTransformer/OneHotEncoder; the xgboost
# types show up only in the xgboost pipeline. All three are standard library types
# from packages this project already depends on deliberately, not arbitrary
# third-party code -- explicitly trusting them is narrow, not "trust everything".
SKOPS_TRUSTED_TYPES = ["numpy.dtype", "xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


def configure_mlflow() -> None:
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    print(f"MLflow tracking URI: {config.MLFLOW_TRACKING_URI}")
    print(f"MLflow experiment: {config.MLFLOW_EXPERIMENT_NAME}")


def log_model_run(
    model_name: str, build_fn, param_grid: dict, X: pd.DataFrame, y: pd.Series,
    outer_splits: int = None, outer_repeats: int = None, inner_splits: int = None,
):
    """One MLflow run per model: nested-CV params/metrics (every outer fold logged
    as a step-metric, not just the mean) plus the final fitted pipeline artifact.

    outer_splits/outer_repeats/inner_splits default to config's production settings;
    tests pass small values for a cheap run.
    """
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_param("model", model_name)
        mlflow.log_param("param_grid", str(param_grid))
        mlflow.log_param("outer_cv_splits", outer_splits or config.OUTER_CV_SPLITS)
        mlflow.log_param("outer_cv_repeats", outer_repeats or config.OUTER_CV_REPEATS)
        mlflow.log_param("inner_cv_splits", inner_splits or config.INNER_CV_SPLITS)
        mlflow.log_param("n_train_rows", len(X))
        mlflow.log_param("n_features", X.shape[1])
        mlflow.log_param("random_seed", config.RANDOM_SEED)

        print(f"\n[{model_name}] running nested CV...")
        raw_scores = evaluate.run_nested_cv(
            build_fn(), param_grid, X, y,
            outer_splits=outer_splits, outer_repeats=outer_repeats, inner_splits=inner_splits,
        )
        for metric, scores in raw_scores.items():
            for i, score in enumerate(scores):
                mlflow.log_metric(f"{metric}_fold", float(score), step=i)
            mlflow.log_metric(f"{metric}_mean", float(scores.mean()))
            mlflow.log_metric(f"{metric}_std", float(scores.std(ddof=1)))

        print(f"[{model_name}] selecting final hyperparameters on full training set...")
        best_pipeline = evaluate.select_final_hyperparameters(build_fn(), param_grid, X, y)
        for k, v in best_pipeline.named_steps["clf"].get_params().items():
            mlflow.log_param(f"final_clf__{k}", v)

        mlflow.sklearn.log_model(best_pipeline, name="model", skops_trusted_types=SKOPS_TRUSTED_TYPES)

        summary = evaluate.summarize_fold_scores(raw_scores)
        print(f"[{model_name}] logged as run {run.info.run_id}")
        print(summary.to_string())
        return best_pipeline


def log_calibration_and_interpretability_run(
    best_lr_pipeline, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
) -> None:
    with mlflow.start_run(run_name="logistic_regression_calibration_and_interpretability") as run:
        mlflow.log_param("model", "logistic_regression")
        mlflow.log_param("stage", "calibration_and_interpretability")

        calibration_results = evaluate.run_calibration_analysis(best_lr_pipeline, X_train, y_train)
        for name, result in calibration_results.items():
            mlflow.log_metric(f"brier_{name}_mean", float(result["fold_brier"].mean()))
            mlflow.log_metric(f"brier_{name}_std", float(result["fold_brier"].std(ddof=1)))

        test_metrics = interpret.evaluate_on_test_set(best_lr_pipeline, X_test, y_test)
        for k, v in test_metrics.items():
            mlflow.log_metric(f"test_{k}", float(v))

        for artifact_name in ["calibration_curve.png", "permutation_importance.png", "shap_importance.png"]:
            path = config.REPORTS_DIR / artifact_name
            if path.exists():
                mlflow.log_artifact(str(path))
            else:
                print(f"WARNING: {path} not found, skipping (run earlier phases' scripts first)")

        print(f"\nLogged calibration + interpretability run: {run.info.run_id}")


if __name__ == "__main__":
    configure_mlflow()

    X_train, y_train = train.load_train_data()
    test_df = pd.read_csv(config.TEST_CSV)
    X_test = test_df[config.FEATURE_COLUMNS]
    y_test = test_df[config.BINARY_TARGET_COLUMN]

    best_pipelines = {}
    for model_name, (build_fn, param_grid) in train.MODEL_REGISTRY.items():
        best_pipelines[model_name] = log_model_run(model_name, build_fn, param_grid, X_train, y_train)

    log_calibration_and_interpretability_run(
        best_pipelines["logistic_regression"], X_train, y_train, X_test, y_test,
    )

    print("\n" + "=" * 90)
    print("MLFLOW UI LISTING (mlflow.search_runs)")
    print("=" * 90)
    runs_df = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT_NAME])
    display_cols = ["run_id", "status", "tags.mlflow.runName"] + sorted(
        c for c in runs_df.columns if c.startswith("params.model") or c.endswith("_mean")
    )
    print(runs_df[display_cols].to_string(index=False))
    print(f"\nTotal logged runs: {len(runs_df)}")
    print(f"\nTo browse interactively: mlflow ui --backend-store-uri {config.MLFLOW_TRACKING_URI}")
