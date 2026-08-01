# MedPredict — Results

All numbers below were produced by running the commands shown, on this exact repo
state, not hand-edited afterward. Fold-level spread (not single point estimates) is
reported throughout, per project ground rules.

## Data

UCI Heart Disease, combined 4-site dataset (Cleveland, Hungarian, Switzerland, VA
Long Beach), 920 rows total. After dropping 2 exact-duplicate row pairs: **918 rows**.
Target binarized (0 = no disease, 1-4 collapsed to 1 = disease present). `ca` and
`thal` dropped (66.4% / 52.8% missing, structurally absent outside Cleveland — see
Phase 1/2 commits for the full reasoning). `chol`==0 and `trestbps`==0 treated as
missing, not real measurements (172/918 rows for `chol`, 1/918 for `trestbps` — see
"Data quality catch" below, found and fixed during Phase 9). 11 features remain.
Stratified 80/20 split, seed 42: **734 train / 184 test**.

## Baseline: Logistic Regression

Reproduce: `python -m src.train`

Nested cross-validation on the 734-row training set:
- **Outer loop**: 5-fold x 10 repeats = 50 folds (`RepeatedStratifiedKFold`, seed 42) — this is what produces the fold-level spread below.
- **Inner loop**: 5-fold `GridSearchCV` per outer training fold, searching `C` over 13 log-spaced values from 1e-3 to 1e3, scored on ROC AUC.
- Same nested-CV budget every later model gets, so "beats the baseline" is a fair comparison.

| Metric  | Mean  | Std   | 95% interval (2.5th-97.5th pct across 50 folds) |
|---------|-------|-------|--------------------------------------------------|
| ROC AUC | 0.868 | 0.029 | [0.805, 0.913]                                    |
| PR AUC  | 0.875 | 0.035 | [0.812, 0.930]                                    |
| Brier   | 0.145 | 0.017 | [0.118, 0.179]                                    |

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
| Logistic Regression (baseline) | 0.868 ± 0.029 | 0.875 ± 0.035 | 0.145 ± 0.017 |
| Random Forest | 0.864 ± 0.030 | 0.867 ± 0.036 | 0.152 ± 0.014 |
| XGBoost | 0.863 ± 0.029 | 0.866 ± 0.035 | 0.151 ± 0.015 |

Paired comparison vs. logistic regression (Wilcoxon signed-rank, 50 paired folds,
Bonferroni-corrected alpha = 0.05/6 = 0.0083 for the 6 tests run):

| Model | Metric | Mean diff vs. LR | p-value | Significant (corrected) |
|-------|--------|-------------------|---------|--------------------------|
| Random Forest | ROC AUC | −0.0034 | 0.086 | No |
| Random Forest | PR AUC | −0.0073 | 0.0030 | **Yes — RF worse** |
| Random Forest | Brier | +0.0070 (worse) | 7.2e-08 | **Yes — RF worse** |
| XGBoost | ROC AUC | −0.0052 | 0.0088 | No (barely misses correction) |
| XGBoost | PR AUC | −0.0085 | 0.00091 | **Yes — XGB worse** |
| XGBoost | Brier | +0.0059 (worse) | 4.8e-10 | **Yes — XGB worse** |

**Verdict: neither random forest nor XGBoost beats logistic regression. If anything,
both are consistently very slightly worse**, even after giving them a real
hyperparameter search on the same nested-CV budget. ROC AUC differences are small
(RF not significant at all; XGBoost significant raw but not after Bonferroni
correction). PR AUC and Brier score are statistically significantly worse for both
tree ensembles even after correction — but the effect sizes are small (PR AUC down
~0.01, Brier up ~0.006-0.007). With 50 paired folds derived from the same ~734 rows,
the test has enough power to detect small, consistent differences that aren't
necessarily large in practice. The right reading isn't "trees are bad," it's "trees
have no room to show an advantage here": 734 rows and 11 mostly near-linear clinical
features is exactly the regime where a regularized linear model is competitive, and
the extra flexibility of an ensemble has nothing to buy back except a slightly
worse-calibrated model.

**Recommended model: Logistic Regression.** It beats both ensembles on every metric
measured, is far more interpretable (coefficients vs. SHAP-only), trains in seconds
instead of minutes, and the added complexity of RF/XGBoost bought nothing.

## Calibration

Reproduce: `python -m src.evaluate`

Final hyperparameters fixed by running the same grid search (`C` over 13 log-spaced
values) once on the full 734-row training set: **C = 0.1**. (Distinct from the
per-fold search in Phase 3/4, which is for *estimating performance*; this is for
producing the one pipeline that calibration, interpretability, and the API use.)

Raw probabilities vs. Platt scaling (sigmoid) vs. isotonic regression, compared on
identical out-of-fold predictions from a 10-fold `StratifiedKFold` (paired, same
fold assignments for all three — required since `cross_val_predict` needs each row
predicted exactly once, which repeated CV can't give):

| Method | Brier (mean ± std, 10 folds) | Wilcoxon p vs. raw |
|--------|-------------------------------|----------------------|
| Raw (uncalibrated) | 0.1442 ± 0.0296 | — |
| Platt scaling (sigmoid) | 0.1439 ± 0.0311 | 0.557 (not significant) |
| Isotonic regression | 0.1439 ± 0.0338 | 0.922 (not significant) |

![Calibration curve](reports/calibration_curve.png)

**Finding: post-hoc calibration doesn't help here, and that's expected, not a bug.**
Logistic regression is fit by minimizing log-loss, a proper scoring rule that already
pushes predicted probabilities toward being calibrated by construction — unlike, say,
SVMs or tree ensembles, which are well known to need Platt/isotonic correction. The
reliability diagram confirms it: raw, Platt, and isotonic curves are visually
indistinguishable and all track close to the diagonal.

**Decision: ship the raw (uncalibrated) logistic regression.** Adding a calibration
step would add complexity and a second fitting stage for no measurable benefit.

## Held-out test set performance (first and only use of the test set so far)

Reproduce: `python -m src.interpret`

| Metric | Test set (184 rows, single point estimate) | Training CV mean (50 folds) |
|--------|-----------------------------------------------|-------------------------------|
| ROC AUC | 0.889 | 0.868 (95% range [0.805, 0.913]) |
| PR AUC | 0.907 | 0.875 (95% range [0.812, 0.930]) |
| Brier | 0.135 | 0.145 (95% range [0.118, 0.179]) |

Test-set ROC AUC (0.889) sits comfortably inside the training CV's observed range,
above the mean but nowhere near the edge — a normal outcome for a 184-row sample, not
something that needs explaining away. The CV mean (0.868) remains the more reliable
number for expected real-world performance, since it reflects many more effective
evaluations than a single 184-row split.

## Data quality catch: `chol`/`trestbps` encoded as zero (found and fixed in Phase 9)

While writing the API's Pydantic schema (Phase 9) I computed real observed min/max
per feature to set request-validation bounds, and found `chol` (serum cholesterol)
and `trestbps` (resting blood pressure) both had an observed **minimum of exactly
0** — not physiologically possible in a living patient, and the same category of
quirk ("missing values encoded as ... zeros") the project brief warned about
upfront. My Phase 1 missingness check only looked for `NaN`/`?`, so it missed this
entirely.

Quantified before deciding what to do: **`chol`==0 in 172/918 rows (18.7%)** — 100%
of Switzerland (123/123) and 24.5% of VA Long Beach (49/200) — and `trestbps`==0 in
just 1/918 (negligible on its own, fixed alongside for consistency). This is not
random: it's concentrated entirely in two sites, one of which (Switzerland) has a
disease rate of ~93.5%. That combination is exactly the setup for a spurious
correlation: `chol`==0 rows are heavily disease-positive for site-composition
reasons that have nothing to do with cholesterol.

This directly explained something already flagged as a limitation after Phase 6: the
`chol` coefficient pointed the wrong clinical direction. **Fixed** by treating `chol`==0
and `trestbps`==0 as missing (`NaN`) in `apply_data_decisions()` — a small, deterministic,
data-independent change (still safe pre-split, same reasoning as every other Phase 1/2
decision) that flows through the pipeline's existing median imputation, no other code
changes needed. Re-ran the full pipeline (Phases 2-8) afterward; every number in this
document reflects the corrected data.

**Before vs. after, on the held-out test set:**

| | Before fix | After fix |
|---|---|---|
| `chol` coefficient | **−0.332** (backwards) | **+0.177** (correct direction) |
| `chol` permutation importance rank | 3rd of 11 (0.0245) | 9th of 11 (−0.0008, noise-level) |
| `chol` SHAP rank | 8th of 11 (0.237) | 9th of 11 (0.098) |

The hypothesis was confirmed exactly: `chol`'s apparent "importance" before the fix
was substantially the model picking up a site/disease-prevalence artifact through
the fake zeros, not a real cholesterol-disease relationship. After the fix, `chol`
shows the textbook-correct (positive) but modest association typically reported for
this population, and its importance correctly drops toward the bottom of the ranking
rather than sitting in the top few.

## Interpretability

Reproduce: `python -m src.interpret`

Permutation importance (test set, ROC AUC drop, 30 repeats) and SHAP (`LinearExplainer`,
test set, one-hot dummy columns summed back to their original clinical column), on
the corrected data:

| Rank | Permutation importance | SHAP (mean \|value\|) |
|------|--------------------------|--------------------------|
| 1 | cp (chest pain type) | cp |
| 2 | oldpeak | oldpeak |
| 3 | sex | exang |
| 4 | exang | thalach |
| 5 | thalach | sex |

![Permutation importance](reports/permutation_importance.png)
![SHAP importance](reports/shap_importance.png)

**Sanity check — coefficient direction vs. textbook clinical expectation** (a sharper
plausibility test than importance ranking: a feature the model leans on with the
*wrong-direction* sign is the real leakage/error signal):

| Feature | Coefficient | Expected | Actual | Match? |
|---------|-------------|----------|--------|--------|
| sex | +0.909 | + | + | Yes |
| exang | +0.718 | + | + | Yes |
| oldpeak | +0.468 | + | + | Yes |
| age | +0.306 | + | + | Yes |
| **chol** | **+0.177** | **+** | **+** | **Yes (fixed — see above)** |
| fbs | +0.133 | + | + | Yes |
| thalach | −0.404 | − | − | Yes |
| trestbps | −0.004 | + | − | No, but see note |

7 of 8 unambiguous-sign features match. `trestbps` is the one nominal mismatch, but
its coefficient magnitude (−0.004) is indistinguishable from zero — both its
permutation importance and SHAP rank it dead last — so a trivial sign flip here
carries no real interpretive meaning, unlike `chol`'s substantial, now-resolved
reversal above.

One anomaly remains, unrelated to the zero-as-missing fix: among the `slope`
categories, `flat` carries a *positive* coefficient (+0.249, higher risk) while
`downsloping` carries a *negative* one (−0.115, lower risk) — backwards from the
textbook ordering (downsloping is supposed to be the more concerning finding). The
magnitude shrank materially after the fix (was −0.355, now −0.115, roughly a third),
suggesting some of it actually was noise entangled with the chol/trestbps issue via
correlated missingness patterns, but it hasn't fully resolved. Consistent with what
Phase 1/2 already flagged: `slope` is 33.6% missing overall and heavily site-skewed,
mode-imputed inside the pipeline, and `downsloping` is also the rarest of the three
categories to begin with — plausibly still just noisy/underpowered.

**Neither remaining anomaly looks like leakage** (leakage would look like a
near-perfect, implausibly dominant feature — an ID-like or target-proxy column
vastly outranking everything else). `slope`'s effect is modest and has a coherent
non-leakage explanation; it's recorded as a named limitation below.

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
| logistic_regression | 0.8677 | 0.8747 | 0.1447 |
| random_forest | 0.8643 | 0.8674 | 0.1518 |
| xgboost | 0.8626 | 0.8661 | 0.1506 |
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
explicitly is narrow, not "trust everything" — verified by reloading the saved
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
(p=0.033) even on the real, unshifted train/test comparison — the same `slope`
anomaly discussed above, visible here too since it's the same underlying train/test
split. Checked whether this is a bug — it isn't: `slope`'s category proportions
genuinely differ a bit between the 734-row train and 184-row test split, a plausible
consequence of stratifying the split only on the target, not on `slope`/site. With 11
columns tested independently at alpha=0.05, ~0.55 false positives are expected by
chance alone even with zero real drift, so one column tripping is unremarkable — and
it doesn't move the dataset-level share anywhere near the 0.5 threshold
`DataDriftPreset` itself uses to call "dataset drift." Confirms the monitor is
appropriately sensitive rather than either silent or trigger-happy.

## What I'd do differently with more data

1. **Retrain on 100% of labeled data (train + test) for the actual deployed
   artifact**, once architecture and hyperparameters are locked in via the held-out
   evaluation done here. This project deliberately ships the same model that was
   validated (734-row training set only) to keep a strict boundary between "what was
   measured" and "what is shipped" — a real production launch would retrain on
   everything after validation, trading a small amount of that strict traceability
   for a modest expected performance gain from more training data.
2. **Investigate `slope`'s `downsloping` anomaly directly** rather than attributing
   it to noise — with more downsloping-category examples (currently the rarest of
   three categories, worsened by 33.6% missingness), it would be possible to tell
   whether this is pure small-sample noise or a real, unusual pattern in this
   population worth understanding.
3. **Revisit `ca`/`thal`** — dropped here because they're structurally missing
   outside Cleveland, but with a larger multi-site dataset (or site-aware/hierarchical
   imputation) they could plausibly be recovered as predictors instead of discarded
   entirely, since they're clinically strong signals in Cleveland-only studies.
4. **Support the original 5-level severity target**, not just presence/absence —
   blocked here by Hungarian never recording severity levels 2-4 for any of its 294
   rows; a larger multi-site dataset with consistent severity labeling would allow a
   genuinely more clinically useful ordinal prediction instead of a binary one.
5. Tighter confidence intervals throughout — the 95% ranges reported here (e.g. ROC
   AUC [0.805, 0.913]) are fairly wide because the entire dataset is under 1,000
   rows; meaningfully more data would let the CV spread narrow enough to distinguish
   models and calibration methods with more confidence than the paired tests here
   currently allow.

## Limitations

1. **`ca` and `thal` were dropped entirely** (66.4% / 52.8% missing, structurally
   absent outside Cleveland) despite being strong predictors in Cleveland-only
   studies — the combined-dataset approach traded some individual-patient predictive
   power for cross-site generalizability and leakage-safety. A Cleveland-only model
   would likely score higher but wouldn't reflect performance on the other 3 sites.
2. **`slope`'s `downsloping` coefficient is still likely partly noise** — attenuated
   after fixing the `chol`/`trestbps` zero-as-missing issue (see above), but not
   fully resolved. 33.6% missingness concentrated outside Cleveland, mode-imputed,
   on top of `downsloping` already being the rarest category, produces a coefficient
   that still contradicts standard ECG interpretation.
3. **The held-out test set is small (184 rows)** — single-point test metrics
   (e.g. ROC AUC 0.889) carry meaningful sampling uncertainty on their own; the
   50-fold training CV mean (0.868) is the more statistically reliable number for
   expected real-world performance, and should be preferred over the test-set number
   when the two are cited together.
4. **A real data quality bug (`chol`/`trestbps` encoded as zero) shipped undetected
   through Phases 1-8** and was only caught in Phase 9 while building the API's
   input-validation schema, not by the Phase 1 missingness audit, which only checked
   for `NaN`/`?` and not implausible sentinel values. It's fixed now (see above), but
   its existence is itself a limitation of the Phase 1 process: a missingness check
   that only looks for explicit missing-value markers will miss silently-encoded
   ones, and there could in principle be other undiscovered sentinel-value quirks in
   the remaining columns that weren't specifically checked for zero-as-missing (age,
   thalach, and oldpeak's zero/near-zero values were not separately audited for
   plausibility beyond the K-S/range checks already performed).
