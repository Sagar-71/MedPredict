"""Phase 2 leakage audit: prove the train/test split is actually leak-free.

Two independent checks, both runtime-verified (not just asserted by convention):

1. No-overlap: no test row's feature values appear anywhere in train.
2. Row-independence of pre-split cleaning: apply_data_decisions() must produce the
   exact same output for a given row regardless of what other rows are present in
   the batch. This is what "no transformer fitted outside the pipeline" actually
   means for Phase 2, since the only cleaning that exists yet (dedup, column drop,
   target binarization) is deterministic and must not depend on any dataset-level
   statistic (mean, mode, frequency, row count, ...). Once preprocessing.py exists
   (Phase 3+) with real learned transformers, this check is superseded by asserting
   those transformers are only ever .fit() inside a cross-validation fold, not on
   the full training set up front -- that's a Phase 3 addition, not this one.
"""

import pandas as pd

from src import config, data_ingestion


def assert_no_train_test_overlap(train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    feature_cols = config.FEATURE_COLUMNS
    train_hashes = set(pd.util.hash_pandas_object(train_df[feature_cols], index=False))
    test_hashes = set(pd.util.hash_pandas_object(test_df[feature_cols], index=False))
    overlap = train_hashes & test_hashes
    assert not overlap, (
        f"LEAKAGE: {len(overlap)} row(s) with identical feature values appear in both "
        f"train and test."
    )
    print(f"[PASS] No train/test row overlap on {len(feature_cols)} feature columns "
          f"(train={len(train_df)}, test={len(test_df)}).")


def assert_split_reproducible(cleaned_df: pd.DataFrame) -> None:
    train_a, test_a = data_ingestion.split_and_save(cleaned_df, save=False)
    train_b, test_b = data_ingestion.split_and_save(cleaned_df, save=False)
    assert train_a.equals(train_b) and test_a.equals(test_b), (
        "Split is not reproducible: calling split_and_save twice with the same seed "
        "produced different train/test partitions."
    )
    print(f"[PASS] Split is reproducible under fixed seed={config.RANDOM_SEED} "
          f"(re-ran split_and_save twice, identical partitions).")


def assert_cleaning_is_row_independent(raw_df: pd.DataFrame, n_probe_rows: int = 20) -> None:
    """Prove apply_data_decisions() doesn't use any cross-row statistic.

    Take a small probe subset, clean it two ways: alone, and padded with a large
    disjoint chunk of the rest of the dataset. If cleaning were secretly fitting
    something (e.g. an imputer's mean) on the batch it's given, the probe rows'
    cleaned values would differ between the two runs. They must not.
    """
    probe = raw_df.iloc[:n_probe_rows].copy()
    rest = raw_df.iloc[n_probe_rows:].copy()

    cleaned_probe_alone = data_ingestion.apply_data_decisions(probe)
    cleaned_padded = data_ingestion.apply_data_decisions(pd.concat([probe, rest], ignore_index=True))
    cleaned_probe_from_padded = cleaned_padded.iloc[:len(cleaned_probe_alone)].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        cleaned_probe_alone.reset_index(drop=True),
        cleaned_probe_from_padded,
        check_like=False,
    )
    print(f"[PASS] Pre-split cleaning is row-independent: {n_probe_rows} probe rows produced "
          f"identical output whether cleaned alone or padded with {len(rest)} extra rows.")


def run_all() -> None:
    print("Re-downloading raw data for a clean audit run...")
    raw = data_ingestion.download_raw(save=False)
    data_ingestion.validate_schema(raw)

    print("\n--- Check 1: pre-split cleaning is row-independent (no hidden global fit) ---")
    assert_cleaning_is_row_independent(raw)

    cleaned = data_ingestion.apply_data_decisions(raw)

    print("\n--- Check 2: split is reproducible under the fixed seed ---")
    assert_split_reproducible(cleaned)

    train_df, test_df = data_ingestion.split_and_save(cleaned, save=True)

    print("\n--- Check 3: no train/test row overlap ---")
    assert_no_train_test_overlap(train_df, test_df)

    print("\nALL LEAKAGE CHECKS PASSED.")


if __name__ == "__main__":
    run_all()
