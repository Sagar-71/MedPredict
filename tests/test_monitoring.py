import pandas as pd
import pytest

from src import config, data_ingestion, monitoring


@pytest.fixture(scope="module")
def train_test_dfs():
    raw = data_ingestion.download_raw(save=False)
    cleaned = data_ingestion.apply_data_decisions(raw)
    train_df, test_df = data_ingestion.split_and_save(cleaned, save=False)
    return train_df, test_df


def test_shift_age_only_changes_age_column(train_test_dfs):
    _, test_df = train_test_dfs
    shifted = monitoring.shift_age(test_df, years=15)
    assert (shifted["age"] == test_df["age"] + 15).all()
    unchanged_cols = [c for c in config.FEATURE_COLUMNS if c != "age"]
    pd.testing.assert_frame_equal(shifted[unchanged_cols], test_df[unchanged_cols])


def test_drift_monitor_fires_on_deliberately_shifted_age(train_test_dfs):
    train_df, test_df = train_test_dfs
    test_shifted = monitoring.shift_age(test_df, years=15)

    snapshot = monitoring.run_drift_report(train_df, test_shifted)
    per_column, _ = monitoring.parse_drift_results(snapshot)

    age_row = per_column.set_index("column").loc["age"]
    assert age_row["drifted"]
    assert age_row["p_value"] < 1e-10  # shifted case should be overwhelmingly significant


def test_drift_monitor_mostly_quiet_on_unshifted_data(train_test_dfs):
    train_df, test_df = train_test_dfs
    snapshot = monitoring.run_drift_report(train_df, test_df)
    per_column, dataset_summary = monitoring.parse_drift_results(snapshot)

    age_row = per_column.set_index("column").loc["age"]
    assert not age_row["drifted"]
    # dataset-level share must stay well under DataDriftPreset's own 0.5 dataset-drift
    # threshold; a stray column or two tripping at alpha=0.05 by chance is expected
    # and is not the same as the monitor crying wolf on real drift.
    assert dataset_summary["share"] < 0.5
