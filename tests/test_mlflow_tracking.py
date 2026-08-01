import mlflow
import mlflow.sklearn
import pytest

from src import config, data_ingestion, mlflow_tracking, train


@pytest.fixture()
def train_sample():
    raw = data_ingestion.download_raw(save=False)
    cleaned = data_ingestion.apply_data_decisions(raw)
    train_df, _ = data_ingestion.split_and_save(cleaned, save=False)
    X = train_df[config.FEATURE_COLUMNS]
    y = train_df[config.BINARY_TARGET_COLUMN]
    return X, y


@pytest.fixture()
def isolated_mlflow_tracking(tmp_path, monkeypatch):
    db_path = tmp_path / "test_mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.chdir(tmp_path)  # mlflow's default artifact root is relative to cwd
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
    return tracking_uri


def test_log_model_run_persists_params_metrics_and_loadable_model(isolated_mlflow_tracking, train_sample):
    X, y = train_sample
    build_fn, _ = train.MODEL_REGISTRY["logistic_regression"]
    tiny_grid = {"clf__C": [1.0]}

    best_pipeline = mlflow_tracking.log_model_run(
        "logistic_regression", build_fn, tiny_grid, X, y,
        outer_splits=3, outer_repeats=1, inner_splits=2,
    )
    assert best_pipeline is not None

    runs_df = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT_NAME])
    assert len(runs_df) == 1
    row = runs_df.iloc[0]
    assert row["params.model"] == "logistic_regression"
    assert row["status"] == "FINISHED"
    for metric in ["roc_auc_mean", "pr_auc_mean", "brier_mean"]:
        assert f"metrics.{metric}" in runs_df.columns
        assert not (runs_df[f"metrics.{metric}"].isna().all())

    loaded_model = mlflow.sklearn.load_model(f"runs:/{row['run_id']}/model")
    proba = loaded_model.predict_proba(X)[:, 1]
    assert proba.shape[0] == len(X)
    assert all((proba >= 0) & (proba <= 1))
