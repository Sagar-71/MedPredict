import pandas as pd
import pytest

from src import data_ingestion, leakage_audit


@pytest.fixture(scope="module")
def raw_data():
    return data_ingestion.download_raw(save=False)


@pytest.fixture(scope="module")
def cleaned_data(raw_data):
    return data_ingestion.apply_data_decisions(raw_data)


def test_schema_matches_published_description(raw_data):
    data_ingestion.validate_schema(raw_data)


def test_cleaning_drops_expected_duplicates_and_columns(raw_data, cleaned_data):
    assert len(cleaned_data) == len(raw_data) - 2  # 2 duplicate pairs -> 2 rows dropped
    assert "ca" not in cleaned_data.columns
    assert "thal" not in cleaned_data.columns
    assert set(cleaned_data["target"].unique()) <= {0, 1}


def test_cleaning_is_row_independent(raw_data):
    leakage_audit.assert_cleaning_is_row_independent(raw_data)


def test_split_is_reproducible(cleaned_data):
    leakage_audit.assert_split_reproducible(cleaned_data)


def test_no_train_test_row_overlap(cleaned_data):
    train_df, test_df = data_ingestion.split_and_save(cleaned_data, save=False)
    leakage_audit.assert_no_train_test_overlap(train_df, test_df)


def test_split_is_stratified(cleaned_data):
    train_df, test_df = data_ingestion.split_and_save(cleaned_data, save=False)
    train_rate = train_df["target"].mean()
    test_rate = test_df["target"].mean()
    assert abs(train_rate - test_rate) < 0.03
