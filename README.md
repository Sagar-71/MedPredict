# MedPredict

An end-to-end ML pipeline for heart disease risk prediction, built with an emphasis
on methodological correctness over feature count: every preprocessing step that
learns from data lives inside a scikit-learn `Pipeline` fitted only on training
folds, every reported number comes from executed code (see `RESULTS.md`), and a
believable result with honest validation was treated as worth more than an
impressive one that might be leaked.

**Disclaimer**: research/portfolio project only. Not a medical device, not
validated for clinical decision-making.

## Problem

Predict presence of heart disease from 11 clinical features (age, sex, chest pain
type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max
heart rate, exercise-induced angina, ST depression, and ST segment slope), using the
UCI Heart Disease dataset combined across its 4 original sites (Cleveland, Hungary,
Switzerland, VA Long Beach — 918 rows after cleaning). Combining 4 sites instead of
using the more common Cleveland-only subset (303 rows) trades a smaller, cleaner
dataset for a larger, messier, more realistic one: heavy site-dependent missingness,
inconsistent measurement conventions, and (found the hard way — see below) at least
one silently-encoded missing-value quirk that made it through 8 phases of work
before being caught.

## Results

Full methodology, every table, and the reasoning behind each decision are in
[`RESULTS.md`](RESULTS.md) — this is the short version.

**Baseline and model comparison** (nested CV, 5-fold x 10 repeats = 50 outer folds,
training set only, `python -m src.train`):

| Model | ROC AUC | PR AUC | Brier |
|-------|---------|--------|-------|
| **Logistic Regression (recommended)** | **0.868 ± 0.029** | **0.875 ± 0.035** | **0.145 ± 0.017** |
| Random Forest | 0.864 ± 0.030 | 0.867 ± 0.036 | 0.152 ± 0.014 |
| XGBoost | 0.863 ± 0.029 | 0.866 ± 0.035 | 0.151 ± 0.015 |

Neither random forest nor XGBoost beats logistic regression, even with a real
hyperparameter search on the same nested-CV budget — confirmed with a paired
Wilcoxon signed-rank test on matched folds, not just eyeballing overlapping
intervals. Logistic regression is the recommended model: matches or beats both
ensembles, trains in seconds, and is far more interpretable.

Held-out test set (184 rows, touched exactly once, `python -m src.interpret`): ROC
AUC 0.889, PR AUC 0.907, Brier 0.135 — consistent with the training CV estimate.

**Calibration** (`python -m src.evaluate`): tested Platt scaling and isotonic
regression against the raw model on identical out-of-fold predictions. Neither
helps (p=0.56 and p=0.92, paired Wilcoxon) — logistic regression is already
calibrated by construction, since it's fit by minimizing a proper scoring rule.
Shipping the raw, uncalibrated model.

## What I'd do differently with more data

1. Retrain on 100% of labeled data (train + test) for the actual deployed artifact, once architecture/hyperparameters are locked in — this project deliberately ships the exact model that was validated instead.
2. Investigate the `slope` "downsloping" coefficient anomaly directly rather than attributing it to noise — needs more examples of the rarest category to tell noise from signal.
3. Revisit `ca`/`thal` (dropped for structural missingness) with site-aware imputation instead of outright dropping.
4. Support the original 5-level severity target instead of forcing binary — blocked here by one site (Hungarian) never recording severity levels 2-4.
5. Tighter confidence intervals throughout — under 1,000 total rows makes the reported 95% ranges fairly wide.

## Limitations

1. **`ca` and `thal` dropped entirely** (66.4% / 52.8% missing, structurally absent outside Cleveland) — likely costs some individual-patient predictive power relative to Cleveland-only studies, traded for cross-site generalizability.
2. **`slope`'s `downsloping` coefficient still contradicts standard ECG interpretation** — attenuated but not resolved by the data quality fix below; most likely still-noisy given 33.6% missingness and being the rarest category.
3. **The held-out test set is small (184 rows)** — treat the 50-fold training CV mean as the more statistically reliable number over any single test-set point estimate.
4. **A real data quality bug shipped undetected through 8 of 9 phases.** `chol` and `trestbps` both had physiologically-impossible zero values (172/918 rows for `chol`, 18.7%) that the Phase 1 missingness audit missed because it only checked for `NaN`/`?`, not implausible sentinel values. Caught while building this API's input-validation schema, fixed, and the full pipeline re-run — see `RESULTS.md` for the before/after evidence (the fix flipped `chol`'s coefficient from clinically backwards to correct). Its existence for that long is itself the limitation: an automated missingness check that only looks for explicit markers will miss silently-encoded ones.

## Project structure

```
src/
  config.py            # single source of config: paths, seed, CV settings, bounds
  data_ingestion.py     # Phase 1-2: download, validate, profile, clean, split
  leakage_audit.py       # Phase 2: proves the split and cleaning don't leak
  preprocessing.py       # ColumnTransformer (impute, scale, one-hot), fit inside CV only
  train.py                # Phase 3-4: nested CV, logistic regression / RF / XGBoost
  evaluate.py             # Phase 3-5: metric aggregation, paired comparison, calibration
  interpret.py            # Phase 6: permutation importance, SHAP, coefficient sanity check
  mlflow_tracking.py      # Phase 7: MLflow experiment logging
  monitoring.py           # Phase 8: Evidently drift detection
  api_server.py           # Phase 9: FastAPI prediction endpoint
  dashboard.py            # Phase 9: Streamlit UI
run_pipeline.py            # reproduces every number in RESULTS.md from a fresh clone
RESULTS.md                  # full methodology and results, phase by phase
```

## Setup

Requires Python 3.12.

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` is a full pinned dependency freeze (not just direct dependencies)
for byte-for-byte reproducibility. See its header comments for two environment
quirks worth knowing about: an `evidently`/`nltk` import-security false-positive
(handled automatically in code) and why `pywin32` carries a platform marker.

## Reproduce everything

```bash
python run_pipeline.py
```

Runs data ingestion, the leakage audit, training/model comparison, calibration,
interpretability, and drift monitoring in sequence (~5 minutes) — reproduces every
number in `RESULTS.md`. Not included by default: `python -m src.mlflow_tracking`,
which re-runs the same nested CV a second time purely to persist already-computed
numbers into MLflow's tracking store; run it separately if you want the MLflow UI
populated (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).

## Tests

```bash
pytest tests/ -v
```

28 tests covering the leakage audit, training/CV pipeline, calibration,
interpretability, MLflow logging, drift monitoring, and the API (valid request,
out-of-range value, invalid categorical code, missing field).

## Run the API

```bash
uvicorn src.api_server:app --reload
```

`POST /predict` with a JSON body of the 11 features (see `/docs` for the full
schema with value ranges) returns `{"probability": ..., "model_version": ...}`.
`GET /health` for a liveness check.

## Run the dashboard

```bash
streamlit run src/dashboard.py
```

Interactive form for the same model, self-contained (fits its own model at
startup, same as the API — no need to run the API separately).

## CI

`.github/workflows/ci.yml` installs dependencies, runs the test suite, runs the
full pipeline, verifies expected artifacts exist, and smoke-tests the API — on
every push/PR to `main`.
