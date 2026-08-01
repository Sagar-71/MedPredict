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

## What I'd do differently with more data

*(to be filled in once later phases give more to compare against)*

## Limitations

*(to be filled in — Phase 9 requires at least three real, named weaknesses)*
