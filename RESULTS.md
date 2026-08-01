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

## What I'd do differently with more data

*(to be filled in once later phases give more to compare against)*

## Limitations

*(to be filled in — Phase 9 requires at least three real, named weaknesses)*
