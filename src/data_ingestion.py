"""Download, validate, and profile the combined 4-site UCI Heart Disease dataset.

Phase 1 scope only: this module downloads and profiles. It deliberately does not
clean, impute, or split anything -- those decisions belong to the user and later
phases (split in Phase 2, imputation/encoding inside preprocessing.py's Pipeline).
"""

import io
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def _fetch_site_file(site: str) -> str:
    url = config.UCI_HEART_DISEASE_BASE_URL + config.UCI_SITE_FILES[site]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to download '{site}' from {url}: {e}") from e


def download_raw(save: bool = True) -> pd.DataFrame:
    """Download all 4 site files, tag each row with its source site, and combine."""
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for site in config.UCI_SITE_FILES:
        raw_text = _fetch_site_file(site)
        if save:
            (config.DATA_RAW_DIR / config.UCI_SITE_FILES[site]).write_text(raw_text, encoding="utf-8")
        df_site = pd.read_csv(
            io.StringIO(raw_text),
            header=None,
            names=config.COLUMN_NAMES,
            na_values="?",
        )
        df_site.insert(0, "site", site)
        frames.append(df_site)
    combined = pd.concat(frames, ignore_index=True)
    if save:
        combined.to_csv(config.DATA_RAW_DIR / "combined_raw.csv", index=False)
    return combined


def validate_schema(df: pd.DataFrame) -> None:
    """Assert row/column counts match the published description. Raises on mismatch."""
    errors = []

    actual_total = len(df)
    if actual_total != config.EXPECTED_TOTAL_ROWS:
        errors.append(f"total rows: expected {config.EXPECTED_TOTAL_ROWS}, got {actual_total}")

    for site, expected_n in config.EXPECTED_SITE_ROW_COUNTS.items():
        actual_n = (df["site"] == site).sum()
        if actual_n != expected_n:
            errors.append(f"site '{site}': expected {expected_n} rows, got {actual_n}")

    expected_cols = set(config.COLUMN_NAMES) | {"site"}
    actual_cols = set(df.columns)
    if actual_cols != expected_cols:
        errors.append(f"columns: expected {sorted(expected_cols)}, got {sorted(actual_cols)}")

    if errors:
        raise AssertionError("Schema validation failed:\n  " + "\n  ".join(errors))


def apply_data_decisions(df: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, data-independent cleaning decided with the user in Phase 1.

    Every operation here is a fixed rule (drop a named column, drop exact duplicate
    rows, remap a value) -- none of it computes a statistic over the dataset (no
    mean/median/mode/frequency), so it is safe to apply before the train/test split
    without leaking test-set information. Contrast with imputation/scaling/encoding,
    which DO learn from data and must live inside preprocessing.py's Pipeline, fitted
    on training folds only.
    """
    out = df.copy()

    n_before = len(out)
    out = out.drop_duplicates(subset=config.COLUMN_NAMES, keep="first").reset_index(drop=True)
    n_dropped_dupes = n_before - len(out)

    out = out.drop(columns=config.DROPPED_COLUMNS)

    zero_counts = {}
    for col in config.ZERO_AS_MISSING_COLUMNS:
        zero_counts[col] = int((out[col] == 0).sum())
        out[col] = out[col].replace(0, np.nan).astype(float)

    out[config.BINARY_TARGET_COLUMN] = (out[config.RAW_TARGET_COLUMN] > 0).astype(int)
    out = out.drop(columns=[config.RAW_TARGET_COLUMN])

    print(f"apply_data_decisions: dropped {n_dropped_dupes} duplicate rows "
          f"({n_before} -> {len(out)}), dropped columns {config.DROPPED_COLUMNS}, "
          f"zeroed-out-as-missing counts {zero_counts}, "
          f"binarized '{config.RAW_TARGET_COLUMN}' -> '{config.BINARY_TARGET_COLUMN}'")
    return out


def split_and_save(df: pd.DataFrame, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split on the binary target, fixed seed, held out before
    anything else (imputation, scaling, encoding, feature selection) touches the data.
    """
    train_df, test_df = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_SEED,
        stratify=df[config.BINARY_TARGET_COLUMN],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    if save:
        config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(config.TRAIN_CSV, index=False)
        test_df.to_csv(config.TEST_CSV, index=False)

    return train_df, test_df


def get_train_test_data(save: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full in-memory pipeline: download, clean, split -- no dependency on a
    previously-saved train.csv/test.csv. Deterministic (fixed seed), so this
    always reproduces the exact same split saved to disk by the CLI pipeline.

    Use this in anything that must work standalone without the pipeline having
    been run first (the API, the dashboard, tests). Downstream pipeline scripts
    (train.py, interpret.py, mlflow_tracking.py) intentionally use
    train.load_train_data() instead, which reads the canonical saved split --
    that's correct for them, since they're meant to run after data_ingestion.py.
    """
    raw = download_raw(save=save)
    cleaned = apply_data_decisions(raw)
    return split_and_save(cleaned, save=save)


def print_data_dictionary() -> None:
    print("=" * 90)
    print("DATA DICTIONARY  (source: heart-disease.names, section 7)")
    print("=" * 90)
    for col in config.COLUMN_NAMES:
        entry = config.DATA_DICTIONARY[col]
        tag = " [TARGET]" if col == config.TARGET_COLUMN else ""
        print(f"\n{col}{tag}  ({entry['type']})")
        print(f"  {entry['description']}")
        if "values" in entry:
            for k, v in entry["values"].items():
                print(f"    {k} = {v}")
        if "note" in entry:
            print(f"  NOTE: {entry['note']}")


def print_missingness_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("MISSINGNESS  (overall, then broken down by site)")
    print("=" * 90)
    overall = df.isna().sum()
    overall_pct = (overall / len(df) * 100).round(1)
    table = pd.DataFrame({"missing_count": overall, "missing_pct": overall_pct})
    table = table[table["missing_count"] > 0].sort_values("missing_count", ascending=False)
    print("\nOverall (n=%d rows):" % len(df))
    print(table.to_string())

    print("\nBy site (missing count per column, columns with 0 missing everywhere omitted):")
    cols_with_any_missing = table.index.tolist()
    by_site = df.groupby("site")[cols_with_any_missing].apply(lambda g: g.isna().sum())
    print(by_site.to_string())

    print("\nRows per site (for context):")
    print(df["site"].value_counts().to_string())


def print_class_balance(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("CLASS BALANCE")
    print("=" * 90)
    print("\nFull 5-level 'num' distribution, overall:")
    print(df[config.TARGET_COLUMN].value_counts().sort_index().to_string())

    print("\nFull 5-level 'num' distribution, by site:")
    print(pd.crosstab(df["site"], df[config.TARGET_COLUMN]).to_string())

    print("\nIf binarized (0 = no disease, 1-4 -> 1 = disease present):")
    binarized = (df[config.TARGET_COLUMN] > 0).astype(int)
    counts = binarized.value_counts().sort_index()
    pct = (counts / len(df) * 100).round(1)
    print(pd.DataFrame({"count": counts, "pct": pct}).to_string())


def print_duplicates_report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("DUPLICATES")
    print("=" * 90)
    feature_cols = [c for c in config.COLUMN_NAMES if c != config.TARGET_COLUMN]

    full_dupes = df.duplicated(subset=["site"] + config.COLUMN_NAMES, keep=False)
    print(f"\nExact duplicate rows within the same site (all 14 columns + site match): {full_dupes.sum()}")
    if full_dupes.sum() > 0:
        print(df.loc[full_dupes, ["site"] + config.COLUMN_NAMES].sort_values(["site"] + feature_cols).to_string())

    cross_site_dupes = df.duplicated(subset=config.COLUMN_NAMES, keep=False)
    print(f"\nRows identical across ALL 14 columns (including target), ignoring site: {cross_site_dupes.sum()}")

    feature_only_dupes = df.duplicated(subset=feature_cols, keep=False)
    print(f"Rows with identical features (13 cols, excluding target/site) -- possible re-tested patients: {feature_only_dupes.sum()}")


def profile(df: pd.DataFrame) -> None:
    print_data_dictionary()
    print_missingness_table(df)
    print_class_balance(df)
    print_duplicates_report(df)


if __name__ == "__main__":
    print("Downloading UCI Heart Disease combined dataset (4 sites)...")
    data = download_raw(save=True)
    print(f"Downloaded and combined: {data.shape[0]} rows x {data.shape[1]} columns")
    print(f"Saved raw site files + combined_raw.csv to {config.DATA_RAW_DIR}")

    print("\nValidating schema against published description...")
    validate_schema(data)
    print("Schema validation PASSED: row counts and columns match heart-disease.names exactly.")

    profile(data)

    print("\n" + "=" * 90)
    print("APPLYING PHASE 1 DECISIONS (deterministic, pre-split)")
    print("=" * 90)
    cleaned = apply_data_decisions(data)
    print(f"\nFinal feature columns ({len(config.FEATURE_COLUMNS)}): {config.FEATURE_COLUMNS}")
    print(f"Target: '{config.BINARY_TARGET_COLUMN}' (binary)")

    print("\n" + "=" * 90)
    print("PHASE 2: STRATIFIED TRAIN/TEST SPLIT")
    print("=" * 90)
    train_data, test_data = split_and_save(cleaned, save=True)
    print(f"Train: {len(train_data)} rows, Test: {len(test_data)} rows "
          f"(test_size={config.TEST_SIZE}, seed={config.RANDOM_SEED})")
    print(f"Saved to {config.TRAIN_CSV} and {config.TEST_CSV}")
    print("\nTrain target balance:")
    print(train_data[config.BINARY_TARGET_COLUMN].value_counts(normalize=True).sort_index().to_string())
    print("\nTest target balance:")
    print(test_data[config.BINARY_TARGET_COLUMN].value_counts(normalize=True).sort_index().to_string())
    print("\nTrain site distribution:")
    print(train_data["site"].value_counts().to_string())
    print("\nTest site distribution:")
    print(test_data["site"].value_counts().to_string())
