# Reading model diagnostics

Every model notebook ends with a diagnostics section. By default, it shows a short table of safeguards and limitations, plus a before-and-after table for the overlap review.

- A VIF of 10 or more means coefficients should be interpreted carefully. It is not a reason to delete a feature automatically.
- The overlap table shows how many inputs each model uses, how many have high VIFs, the largest VIF, and which inputs were removed.
- The notebook also summarizes missing values, fitting warnings, and the limits of using historical data.
- Every underlying table (class metrics, residuals, drift, folds, influence checks) is saved in `diagnostic_results`.

Set `SHOW_DIAGNOSTIC_DETAILS = True` to see a longer table that explains each result and suggests a next step, along with all the technical output. Diagnostics never change a model on their own. Any suggested change should be tested with training validation.


## What matters most?

1. **Beat the baseline.** Rating MAE/RMSE should be lower than the training-mean baseline. Financial models need useful macro F1 and each class's recall as well as hit precision/F1; majority accuracy alone is insufficient.
2. **Inspect generalization.** Compare training, chronological validation, and later-test performance. KNN can use each training query as its own neighbor, so near-perfect in-sample scores can be misleading.
3. **Review overlapping information.** VIF 1 means no linear overlap, 5–10 merits review, above 10 is high, and infinity indicates exact linear dependence. These are guidelines, not feature-deletion rules. A full-rank matrix has no exact duplicates, but inputs can still be highly correlated.
4. **Review missingness and fitting.** Imputation does not recover unknown budgets. Iteration-limit warnings can require checking scaling, tolerance or `max_iter`.
5. **Document limitations.** Test drift, residuals and probability reliability are descriptive. Safeguards do not prove it would have worked at release time, and they don't remove the bias from choosing among many models.

## Useful next experiments

| Finding | Candidate experiment inside training validation |
|---|---|
| Genre count overlaps with genre flags | Compare removing `n_genres` while retaining the flags. |
| Many overlapping director histories / quadratic terms | Compare simpler history groups and linear vs quadratic terms; retune the penalty for each candidate. Preserve meaningful parent terms when testing interactions. |
| Missing budgets | Compare a missing-budget indicator or a model without budget on the same rating cohort. Do not invent budgets or financial labels. |
| Large training–validation gap | Try stronger penalties, shallower trees, larger leaves, or more neighbors, as appropriate. |
| Weak Moderate success recall | Compare class weights and feature groups; assess macro F1, all-class recall and hit precision together. |
| High hit precision but low recall | Compare the configured hit thresholds on training validation. A lower threshold can find more hits while reducing precision. |
| Unreliable probability estimates | Consider calibration fitted within chronological training validation; do not calibrate against the test set. |

Choose the simplest candidate with competitive validation results. Lower VIF is not itself proof of better predictions.

## Technical scope

[model_diagnostics.py](helpers/model_diagnostics.py) checks the actual transformed **training** matrix, including encoding and polynomial terms. VIF is computed by centered/scaled SVD with an intercept. Exact dependencies receive infinite VIF, constants undefined VIF. PCA models show matrices before and after reduction; full dummy encodings can have expected dependencies. Regularization changes coefficients, not input VIF. Trees do not require independent predictors, although correlations can distort importance interpretation.

The diagnostics also check:

- **Every model:** excluded IDs and outcomes, date separation between training and test, chronological folds, imputation and scaling, PCA, missing values, infinite values after transforms, unseen categories, duplicate rows, drift, baseline comparisons, and convergence.
- **Rating models:** residuals and bias, predictions outside 0–10, and leverage and Cook's distance (OLS only).
- **Financial models:** class balance, metrics for all three classes, Brier score and log loss, and a reliability table for hit vs. everything else. Brier and log loss measure overall probability quality, not just calibration.


## Verify

From the project root:

```bash
python tests/verify_diagnostics.py
python tests/verify_financial_outcomes.py
python app/verify_models.py
```

The first checks VIF numerically against independent OLS, exact dependencies, constants and orthogonal inputs. The second checks financial boundaries, missing values, three-class decisions/metrics and shared datasets. The app verification checks saved predictions, provenance and UI behavior. Model reports fingerprint shared helpers as well as datasets and notebook code.

References: [VIF](https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.variance_inflation_factor.html), [scikit-learn evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html).


## Automatic overlap review in the model notebooks

After the original settings/feature selection, each notebook evaluates three predefined trims using the **same chronological folds inside training**:

| Preset | Inputs excluded from that model (not from the CSV) |
|---|---|
| Drop genre count | `n_genres`; individual genre flags remain. |
| Lean history | Above, plus `dir_years_active_log1p` and `dir_prior_rated_films_log1p`. |
| Lean history + director count | Above, plus `dir_prior_known_films_log1p` and `imdb_director_count`. |

Each director's hit rate, prior-film experience, and no-history flags stay in every version. The trims only test whether the supporting counts add anything. For each trim, the model's settings are retuned (and the hit threshold, for success models), with all preprocessing fit inside each fold.

The top controls declare the simplicity tradeoff **before evaluation**: rating candidates can be within **0.002 MAE** of the best training-validation candidate. Success candidates must meet the existing precision guard, remain within **0.005 hit F1** of the best eligible candidate, and lose at most **0.01 macro F1** relative to the previous selected model. Within those limits, prefer fewer raw predictors. If no trim qualifies, retain the reference. These cutoffs are judgment calls, not statistical tests.

Polynomial trials that expand missing-value indicators can create exact aliases such as an indicator and its square. For trimmed trials, a fold-fitted QR step removes constant/exactly dependent transformed directions in that representation. Its column selection is learned only on training rows; it does not iteratively delete high-VIF features. Original references remain unchanged. PCA already removes zero-variance directions in its retained representation; trees do not require independent inputs.

Diagnostics include **Before / After overlap review** tables with raw/expanded counts, VIF ≥ 10 counts, maximum VIF, validation scores, and excluded inputs. All candidate fold scores are saved in the ignored model reports. The app comparison includes **Before overlap trim**, preserving the previous selected model separately from the new **Validation-selected** model. Test scores are reported after selection and never choose trims.

Run `python tests/verify_overlap_review.py` to check the tolerances, precision/macro-F1 guards, reference fallback, fold isolation, and exact-alias removal.


## Current before/after results

Each row compares the model before and after the overlap review, using the same data and folds. Raw predictors are dataset columns. VIF counts are for the transformed inputs the model actually sees (after PCA, where used).

### Rating models

| Model | Raw predictors | VIF ≥ 10 | Validation MAE | Test MAE |
|---|---:|---:|---:|---:|
| Linear regression | 36 → 31 | 23 → 3 | 0.5178 → 0.5175 | 0.5527 → 0.5501 |
| Ridge | 38 → 33 | 52 → 4 | 0.5169 → 0.5077 | 0.4979 → 0.4985 |
| Lasso | 38 → 33 | 52 → 3 | 0.5086 → 0.5061 | 0.4943 → 0.4963 |
| Elastic net | 38 → 33 | 52 → 3 | 0.5093 → 0.5062 | 0.4949 → 0.4971 |
| Random Forest | 40 → 35 | 23 → 3 | 0.4929 → 0.4939 | 0.5111 → 0.5105 |
| Gradient Boosting | 36 → 31 | 23 → 3 | 0.4864 → 0.4872 | 0.5038 → 0.5034 |
| KNN + PCA | 38 → 33 | 0 → 0 | 0.5545 → 0.5534 | 0.5371 → 0.5381 |
| KNN | 40 → 35 | 23 → 3 | 0.5325 → 0.5286 | 0.5254 → 0.5289 |

### Three-class financial models

| Model | Raw predictors | VIF ≥ 10 | Validation hit F1 | Test macro F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 25 → 25 | 0 → 0 | 0.1687 → 0.1687 | 0.4259 → 0.4259 |
| Random Forest | 32 → 30 | 0 → 0 | 0.1867 → 0.2087 | 0.4130 → 0.4231 |
| Gradient Boosting | 38 → 33 | 23 → 2 | 0.2448 → 0.2453 | 0.4172 → 0.4246 |
| KNN + PCA | 40 → 37 | 0 → 0 | 0.1852 → 0.1852 | 0.4070 → 0.4124 |
| KNN | 40 → 37 | 39 → 18 | 0.1267 → 0.1751 | 0.4044 → 0.4050 |

For ratings, the trims cut high-VIF inputs sharply (from 52 to 3 or 4 for the penalized linear models) and slightly improved validation MAE for most models. Random Forest and Gradient Boosting were slightly worse on validation but stayed within the 0.002 MAE tolerance with fewer predictors. Test MAE barely changed and got slightly worse for Ridge, Lasso, and Elastic Net, so the main gain is a simpler, easier-to-interpret model, not better predictions.

For financial models, the trims helped Random Forest the most (validation hit F1 0.187 → 0.209, test macro F1 0.413 → 0.423). Logistic regression kept all 25 predictors because no trim qualified.

The 70% precision rule applies to the average across validation folds and isn't guaranteed on the test set. The director-history experiment uses a separate nested validation setup, and some of its folds did not meet the goal.

OLS, Ridge, Lasso and Elastic Net rows above are variants of the single [linear-model notebook](rating_models/linear_model.ipynb). Its default diagnostics describe the validation-selected winner; all four variants retain diagnostic summaries in the family report.
