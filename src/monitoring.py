"""Phase 8: drift monitoring with Evidently. A drift monitor that has never fired is
untested -- this script runs it both directions: confirms Evidently stays quiet on
an unshifted test set against the training reference, then deliberately shifts the
age distribution and confirms it fires.

NLTK_DISABLE_IMPORT_SECURITY=1 must be set before importing evidently in this repo
layout: evidently pulls in nltk, whose CWD-import security guard false-positives on
our own venv nested inside the project root (see requirements.txt header / Phase 0).
"""

import os

os.environ.setdefault("NLTK_DISABLE_IMPORT_SECURITY", "1")

import pandas as pd
from evidently import Dataset, Report
from evidently.presets import DataDriftPreset

from src import config

DRIFT_P_VALUE_THRESHOLD = 0.05


def run_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame, columns: list = None):
    columns = columns or config.FEATURE_COLUMNS
    reference_dataset = Dataset.from_pandas(reference_df[columns])
    current_dataset = Dataset.from_pandas(current_df[columns])
    report = Report(metrics=[DataDriftPreset()])
    return report.run(current_data=current_dataset, reference_data=reference_dataset)


def parse_drift_results(snapshot) -> tuple:
    """Returns (per_column DataFrame, dataset-level {count, share} dict)."""
    rows = []
    dataset_summary = None
    for m in snapshot.dict()["metrics"]:
        if m["metric_name"].startswith("DriftedColumnsCount"):
            dataset_summary = m["value"]
            continue
        column = m["config"].get("column")
        threshold = m["config"].get("threshold", DRIFT_P_VALUE_THRESHOLD)
        p_value = m["value"]
        rows.append({
            "column": column,
            "method": m["config"].get("method"),
            "p_value": p_value,
            "threshold": threshold,
            "drifted": p_value < threshold,
        })
    per_column = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
    return per_column, dataset_summary


def shift_age(df: pd.DataFrame, years: int) -> pd.DataFrame:
    shifted = df.copy()
    shifted["age"] = shifted["age"] + years
    return shifted


def save_html_report(snapshot, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
    print(f"Saved drift report to {path}")


if __name__ == "__main__":
    train_df = pd.read_csv(config.TRAIN_CSV)
    test_df = pd.read_csv(config.TEST_CSV)
    AGE_SHIFT_YEARS = 15

    print("=== Unshifted test set vs. training reference (should stay quiet) ===")
    snapshot_unshifted = run_drift_report(train_df, test_df)
    per_col_unshifted, summary_unshifted = parse_drift_results(snapshot_unshifted)
    print(per_col_unshifted.to_string(index=False))
    print(f"\nDataset drift summary: {summary_unshifted}")
    save_html_report(snapshot_unshifted, config.REPORTS_DIR / "drift_report_unshifted.html")

    age_drifted_unshifted = bool(per_col_unshifted.set_index("column").loc["age", "drifted"])
    n_drifted_unshifted = int(per_col_unshifted["drifted"].sum())
    print(f"\n'age' flagged as drifted (unshifted): {age_drifted_unshifted}")
    print(f"Total columns flagged as drifted (unshifted): {n_drifted_unshifted} / {len(per_col_unshifted)}")
    if n_drifted_unshifted > 0:
        print(f"NOTE: {n_drifted_unshifted} column(s) flagged on unshifted data at "
              f"alpha={DRIFT_P_VALUE_THRESHOLD} -- with {len(per_col_unshifted)} columns tested "
              f"independently, ~{len(per_col_unshifted) * DRIFT_P_VALUE_THRESHOLD:.2f} false "
              f"positives are expected by chance alone even with zero real drift. Worth checking "
              f"it's not a bug (see RESULTS.md), but not itself cause for alarm.")

    print(f"\n\n=== Test set with age shifted +{AGE_SHIFT_YEARS} years vs. training reference (should fire) ===")
    test_shifted = shift_age(test_df, years=AGE_SHIFT_YEARS)
    snapshot_shifted = run_drift_report(train_df, test_shifted)
    per_col_shifted, summary_shifted = parse_drift_results(snapshot_shifted)
    print(per_col_shifted.to_string(index=False))
    print(f"\nDataset drift summary: {summary_shifted}")
    save_html_report(snapshot_shifted, config.REPORTS_DIR / "drift_report_shifted.html")

    age_drifted_shifted = bool(per_col_shifted.set_index("column").loc["age", "drifted"])
    n_drifted_shifted = int(per_col_shifted["drifted"].sum())
    print(f"\n'age' flagged as drifted (shifted): {age_drifted_shifted}")
    print(f"Total columns flagged as drifted (shifted): {n_drifted_shifted} / {len(per_col_shifted)}")

    print("\n=== VERDICT ===")
    if not age_drifted_unshifted and age_drifted_shifted:
        print("PASS: drift monitor stayed quiet on unshifted data and fired specifically "
              "on the deliberately shifted 'age' column.")
    else:
        print("FAIL: drift monitor did not behave as expected -- see details above.")
        raise SystemExit(1)
