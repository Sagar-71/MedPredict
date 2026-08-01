# MedPredict — Results

All numbers below were produced by running the commands shown, on this exact repo
state, not hand-edited afterward. Fold-level spread (not single point estimates) is
reported throughout, per project ground rules.

## Data

UCI Heart Disease, combined 4-site dataset (Cleveland, Hungarian, Switzerland, VA
Long Beach), 920 rows total. After dropping 2 exact-duplicate row pairs: **918 rows**.
Target binarized (0 = no disease, 1-4 collapsed to 1 = disease present). `ca` and
`thal` dropped (66.4% / 52.8% missing, structurally absent outside Cleveland — see
Phase 1/2 commits for the full reasoning). 11 features remain. Stratified 80/20
split, seed 42: **734 train / 184 test**. Test set has not been touched by any
model-fitting code yet — everything below is training-set cross-validation only.

## Baseline: Logistic Regression

Reproduce: `python -m src.train`

Nested cross-validation on the 734-row training set:
- **Outer loop**: 5-fold x 10 repeats = 50 folds (`RepeatedStratifiedKFold`, seed 42) — this is what produces the fold-level spread below.
- **Inner loop**: 5-fold `GridSearchCV` per outer training fold, searching `C` over 13 log-spaced values from 1e-3 to 1e3, scored on ROC AUC.
- Same nested-CV budget every later model gets, so "beats the baseline" is a fair comparison.

| Metric  | Mean  | Std   | 95% interval (2.5th-97.5th pct across 50 folds) |
|---------|-------|-------|--------------------------------------------------|
| ROC AUC | 0.871 | 0.027 | [0.821, 0.912]                                    |
| PR AUC  | 0.880 | 0.032 | [0.816, 0.930]                                    |
| Brier   | 0.143 | 0.015 | [0.120, 0.171]                                    |

**This is the number everything else has to beat.** A believable AUC in the high
0.80s on honest nested CV, not a suspicious 0.99 — consistent with what's plausible
for 11 clinical features on ~700 training rows.

Caveat on the interval: the 50 outer folds come from *repeated* k-fold, so folds
across repeats share underlying rows and aren't fully independent samples. Treat the
interval as a descriptive measure of fold-to-fold spread, not a textbook-calibrated
confidence interval.

## Model comparison: + Random Forest, + XGBoost

Reproduce: `python -m src.train`

Random forest and XGBoost added with hyperparameter search inside the same nested-CV
structure (RF: 18 grid combos, `n_estimators`x`max_depth`x`min_samples_leaf`; XGBoost:
12 combos, `n_estimators`x`max_depth`x`learning_rate` — kept modest on purpose, since
734 rows / ~18 encoded columns doesn't support searching a large space without the
inner-CV selection itself overfitting). Crucially, all three models were scored on
**the same 50 outer folds** (same seed, same target), so per-fold scores are a valid
*paired* sample — the comparison below is a Wilcoxon signed-rank test on paired
per-fold differences, not just eyeballing overlapping intervals.

| Model | ROC AUC | PR AUC | Brier |
|-------|---------|--------|-------|
| Logistic Regression (baseline) | 0.871 ± 0.027 | 0.880 ± 0.032 | 0.143 ± 0.015 |
| Random Forest | 0.871 ± 0.029 | 0.870 ± 0.037 | 0.147 ± 0.014 |
| XGBoost | 0.869 ± 0.029 | 0.869 ± 0.038 | 0.146 ± 0.015 |

Paired comparison vs. logistic regression (Wilcoxon signed-rank, 50 paired folds,
Bonferroni-corrected alpha = 0.05/6 = 0.0083 for the 6 tests run):

| Model | Metric | Mean diff vs. LR | p-value | Significant (corrected) |
|-------|--------|-------------------|---------|--------------------------|
| Random Forest | ROC AUC | +0.0002 | 0.81 | No |
| Random Forest | PR AUC | −0.0094 | 0.000016 | **Yes — RF worse** |
| Random Forest | Brier | +0.0040 (worse) | 0.000035 | **Yes — RF worse** |
| XGBoost | ROC AUC | −0.0017 | 0.52 | No |
| XGBoost | PR AUC | −0.0110 | 0.000009 | **Yes — XGB worse** |
| XGBoost | Brier | +0.0023 (worse) | 0.0067 | **Yes — XGB worse** |

**Verdict: neither random forest nor XGBoost beats logistic regression. If anything,
both are very slightly worse, and that's the honest result even after giving them a
real hyperparameter search.** ROC AUC is statistically indistinguishable across all
three (p=0.81, p=0.52 — nowhere near significant). PR AUC and Brier score are
*statistically* significantly worse for both tree ensembles even after Bonferroni
correction — but the effect sizes are tiny (PR AUC down ~0.01, Brier up ~0.002-0.004).
With 50 paired folds derived from the same ~734 rows, the test has enough power to
detect small, consistent differences that aren't necessarily practically meaningful.
The right reading isn't "trees are bad," it's "trees have no room to show an
advantage here": 734 rows and 11 mostly near-linear clinical features is exactly the
regime where a regularized linear model is competitive, and the extra flexibility of
an ensemble has nothing to buy back except a slightly worse-calibrated model.

**Recommended model: Logistic Regression.** It matches or fractionally beats both
ensembles on every metric, is far more interpretable (coefficients vs. SHAP-only),
trains in seconds instead of minutes, and — per the numbers above — the added
complexity of RF/XGBoost bought nothing.

## Calibration

Reproduce: `python -m src.evaluate`

Final hyperparameters fixed by running the same grid search (`C` over 13 log-spaced
values) once on the full 734-row training set: **C = 1.0**. (Distinct from the
per-fold search in Phase 3/4, which is for *estimating performance*; this is for
producing the one pipeline that calibration, interpretability, and the API use.)

Raw probabilities vs. Platt scaling (sigmoid) vs. isotonic regression, compared on
identical out-of-fold predictions from a 10-fold `StratifiedKFold` (paired, same
fold assignments for all three — required since `cross_val_predict` needs each row
predicted exactly once, which repeated CV can't give):

| Method | Brier (mean ± std, 10 folds) | Wilcoxon p vs. raw |
|--------|-------------------------------|----------------------|
| Raw (uncalibrated) | 0.1422 ± 0.0295 | — |
| Platt scaling (sigmoid) | 0.1423 ± 0.0285 | 0.625 (not significant) |
| Isotonic regression | 0.1433 ± 0.0310 | 0.275 (not significant) |

![Calibration curve](reports/calibration_curve.png)

**Finding: post-hoc calibration doesn't help here, and that's expected, not a bug.**
Logistic regression is fit by minimizing log-loss, a proper scoring rule that already
pushes predicted probabilities toward being calibrated by construction — unlike, say,
SVMs or tree ensembles, which are well known to need Platt/isotonic correction. The
reliability diagram confirms it: raw, Platt, and isotonic curves are visually
indistinguishable and all track close to the diagonal, with a mild, consistent dip
in the low-probability region (predicted ~0.1-0.2 but observed rate closer to
~0.15-0.2) shared by all three methods — a real, small overconfidence-at-the-low-end
pattern, not something calibration fixed because it isn't a calibration artifact.
Isotonic regression is very slightly *worse* on this data (though not significantly),
consistent with it being the more flexible, more data-hungry of the two methods —
734 training rows split across 10 calibration folds gives it less to work with.

**Decision: ship the raw (uncalibrated) logistic regression.** Adding a calibration
step would add complexity and a second fitting stage for no measurable benefit.

## Held-out test set performance (first and only use of the test set so far)

Reproduce: `python -m src.interpret`

| Metric | Test set (184 rows, single point estimate) | Training CV mean (50 folds) |
|--------|-----------------------------------------------|-------------------------------|
| ROC AUC | 0.912 | 0.871 (95% range [0.821, 0.912]) |
| PR AUC | 0.932 | 0.880 (95% range [0.816, 0.930]) |
| Brier | 0.122 | 0.143 (95% range [0.120, 0.171]) |

Test-set ROC AUC (0.912) lands right at the *top* of the training CV's observed
range rather than inside its middle — worth naming rather than quietly enjoying.
With only 184 test rows, sampling variance alone is a fully sufficient explanation
(it's within the range the CV folds themselves produced, just at the favorable end),
and there's no mechanism for leakage here since the test set was split before any
fitting occurred and only touched for the first time in this phase. Read this as "the
test split happened to be a relatively easy 184 rows," not as evidence the model is
better than the CV estimate suggests — the CV mean (0.871) is the more trustworthy
number for expected real-world performance.

## Interpretability

Reproduce: `python -m src.interpret`

Permutation importance (test set, ROC AUC drop, 30 repeats) and SHAP (`LinearExplainer`,
test set, one-hot dummy columns summed back to their original clinical column) mostly
agree on what matters:

| Rank | Permutation importance | SHAP (mean \|value\|) |
|------|--------------------------|--------------------------|
| 1 | cp (chest pain type) | cp |
| 2 | oldpeak | exang |
| 3 | chol | oldpeak |
| 4 | sex | sex |
| 5 | exang | age |

![Permutation importance](reports/permutation_importance.png)
![SHAP importance](reports/shap_importance.png)

**Sanity check — coefficient direction vs. textbook clinical expectation** (a sharper
plausibility test than importance ranking: a feature the model leans on with the
*wrong-direction* sign is the real leakage/error signal):

| Feature | Coefficient | Expected | Actual | Match? |
|---------|-------------|----------|--------|--------|
| sex | +1.164 | + | + | Yes |
| exang | +0.996 | + | + | Yes |
| oldpeak | +0.505 | + | + | Yes |
| fbs | +0.309 | + | + | Yes |
| age | +0.335 | + | + | Yes |
| trestbps | +0.022 | + | + | Yes |
| thalach | −0.299 | − | − | Yes |
| **chol** | **−0.332** | **+** | **−** | **No** |

Of the 8 features with an unambiguous textbook-expected sign, 7 match. **`chol` does
not**: the model associates *higher* cholesterol with *lower* predicted risk, backwards
from standard clinical knowledge (cholesterol is a standard Framingham risk factor).
This is not something new my pipeline discovered — it's a well-documented quirk of
this specific dataset discussed elsewhere in the ML/clinical-informatics literature,
usually attributed to referral/selection bias in a catheterization-referred cohort
(e.g. patients with known high cholesterol are more likely to already be on
lipid-lowering therapy by the time it's measured here, attenuating or reversing the
marginal association within this particular sample). It doesn't look like leakage —
the effect is modest in magnitude and there's a documented, biologically-coherent
explanation for a same-dataset artifact — but it's a genuine limitation of trusting
this model's cholesterol coefficient directionally.

A second, smaller anomaly outside the unambiguous-sign table: among the `slope`
categories, `flat` carries a *positive* coefficient (+0.460, higher risk) while
`downsloping` carries a *negative* one (−0.355, lower risk) — backwards from the
textbook ordering (downsloping is supposed to be the more concerning finding, more
associated with ischemia than flat). Most likely explanation, and consistent with
what Phase 1/2 already flagged: `slope` is 33.6% missing overall and heavily
site-skewed (missing in nearly all of Hungarian, half of VA), imputed to the training
mode inside the pipeline; downsloping is also the rarest of the three categories to
begin with, so this coefficient is plausibly just noisy/underpowered rather than
reflecting a real inverted relationship.

**Neither anomaly looks like leakage** (leakage would look like a near-perfect,
implausibly dominant feature — an ID-like or target-proxy column vastly outranking
everything else; both `chol` and `slope`'s effects are modest in magnitude and have
coherent non-leakage explanations). Both are recorded as named limitations below.

## Experiment tracking (MLflow)

Reproduce: `python -m src.mlflow_tracking`, then `mlflow ui --backend-store-uri sqlite:///mlflow.db`

Tracking store is a local sqlite DB (`mlflow.db`, gitignored, regenerable), not the
plain filesystem store the mlflow docs usually show — mlflow 3.x puts the "./mlruns
as a tracking URI" backend into maintenance mode and raises on it by default,
recommending a database backend instead of silently falling back. Went with sqlite
per mlflow's own recommendation rather than suppressing the exception.

4 runs logged, one per model plus one for calibration/interpretability, each with
every outer-CV fold logged as a step-metric (not just the mean), the final
hyperparameters, and the fitted pipeline as a model artifact:

| Run | roc_auc_mean | pr_auc_mean | brier_mean |
|-----|--------------|-------------|------------|
| logistic_regression | 0.8706 | 0.8798 | 0.1434 |
| random_forest | 0.8708 | 0.8704 | 0.1474 |
| xgboost | 0.8689 | 0.8688 | 0.1457 |
| logistic_regression_calibration_and_interpretability | — | — | raw/platt/isotonic Brier + test-set metrics + 3 PNG artifacts |

Numbers match Phases 3-6 exactly, as expected (same fixed seed, same code, just now
persisted to MLflow instead of only stdout).

One more real version-compatibility snag along the way: mlflow's sklearn flavor
defaults to `skops` serialization (a security-hardened alternative to pickle), whose
default trusted-type allowlist doesn't include `xgboost.core.Booster` /
`xgboost.sklearn.XGBClassifier` (or even `numpy.dtype`, which shows up in any fitted
`ColumnTransformer`) — it refused to save until those were explicitly passed via
`skops_trusted_types`. All three are standard types from dependencies this project
already trusts deliberately, not arbitrary third-party code, so trusting them
explicitly is narrow, not "trust everything" -- verified by reloading the saved
model via `mlflow.sklearn.load_model` and confirming it reproduces identical
predictions.

## Drift monitoring (Evidently)

Reproduce: `python -m src.monitoring`

A drift monitor that has never fired is untested, so this runs both directions:
Evidently's `DataDriftPreset` (reference = 734-row training set, current = test set)
against the real, unshifted test set first, then against a deliberately shifted copy
(`age` shifted +15 years for every row) — same reference both times.

| | Unshifted test set | Age shifted +15y |
|---|---------------------|----------------------|
| `age` p-value (K-S test) | 0.879 | **1.5e-46** |
| `age` flagged drifted? | No | **Yes** |
| Columns flagged / 11 | 1 (`slope`, p=0.033) | 2 (`age`, `slope`) |
| Dataset drift share | 0.09 | 0.18 (both well under the preset's own 0.5 dataset-drift threshold) |

**The monitor works as intended**: dead quiet on `age` with real, unshifted data
(p=0.879), and overwhelmingly certain once shifted (p=1.5e-46) — full HTML reports
at `reports/drift_report_unshifted.html` and `reports/drift_report_shifted.html`.

One honest detail worth naming rather than hiding: `slope` is flagged as "drifted"
(p=0.033) even on the real, unshifted train/test comparison. Checked whether this is
a bug — it isn't: `slope`'s category proportions genuinely differ a bit between the
734-row train and 184-row test split (e.g. category 1 is 23.6% of train vs. 16.3% of
test), a plausible consequence of stratifying the split only on the target, not on
`slope`/site, combined with `slope`'s missingness already being heavily site-skewed
(Phase 1/2). With 11 columns tested independently at alpha=0.05, ~0.55 false
positives are expected by chance alone even with zero real drift, so one column
tripping is unremarkable, not a red flag — and it doesn't move the dataset-level
share anywhere near the 0.5 threshold `DataDriftPreset` itself uses to call
"dataset drift." Confirms the monitor is appropriately sensitive rather than either
silent or trigger-happy.

## What I'd do differently with more data

*(to be filled in once later phases give more to compare against)*

## Limitations

1. **`ca` and `thal` were dropped entirely** (66.4% / 52.8% missing, structurally
   absent outside Cleveland) despite being strong predictors in Cleveland-only
   studies — the combined-dataset approach traded some individual-patient predictive
   power for cross-site generalizability and leakage-safety. A Cleveland-only model
   would likely score higher but wouldn't reflect performance on the other 3 sites.
2. **`chol`'s coefficient points the wrong clinical direction** (see Interpretability
   above) — a documented, likely referral-bias-driven quirk of this dataset, not a
   pipeline bug, but it means the model's cholesterol coefficient shouldn't be trusted
   directionally, only used for prediction.
3. **`slope`'s `downsloping` coefficient is likely noise, not signal** — 33.6%
   missingness concentrated outside Cleveland, mode-imputed, on top of `downsloping`
   already being the rarest category, produces a coefficient that contradicts
   standard ECG interpretation.
4. *(more to come from Phases 7-9 — drift monitoring and the wipe-and-reclone test
   may surface additional real weaknesses worth naming here)*
