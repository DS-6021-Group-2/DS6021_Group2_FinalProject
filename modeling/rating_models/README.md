# Predicting viewer ratings

**Target:** TMDB `vote_average`, 0–10. **Data:** [model_data_rating.csv](../../data/model_data_rating.csv), 13,276 movies, including movies with unknown finances.

Use the project Python environment, run notebooks from this folder, and Run All.

## Models

| Notebook | Method |
|---|---|
| [Linear models](linear_model.ipynb) | OLS, Ridge (L2), Lasso (L1), and Elastic Net (L1/L2) in one notebook. Validation MAE selects the winner; currently Lasso, used by the app. |
| [Random Forest](random_forest.ipynb) | Averaged trees. |
| [Gradient Boosting](gradient_boosting.ipynb) | Sequential trees that reduce remaining loss. |
| [KNN](knn.ipynb) | Plain KNN, six compact presets plus the common full-feature reference. |
| [KNN + PCA](knn_pca.ipynb) | Neighbors after standardized dimensionality reduction; includes a no-PCA validation comparison. |

## Tune near the top

- **Linear notebook:** edit each variant’s `settings` / `grid` inside `LINEAR_VARIANTS`. All four share the same preprocessing, folds, feature groups and overlap review.
- **Other notebooks:** `MODEL_SETTINGS` / `PARAM_GRID` set the original reference and candidate settings. Alpha scales differ across penalized estimators.
- `FEATURE_GROUPS_TO_COMPARE`: feature groups added one at a time: movie, then director, actor, and company.
- `OVERLAP_TRIMS` the overlap trims tested after the first round of selection (see Overlap review).
- `SHOW_DIAGNOSTIC_DETAILS`: False shows interpretations; True adds technical tables.
- Keep `CUTOFF_DATE` and `N_VALIDATION_SPLITS` consistent across models.

Gradient Boosting uses an expanded grid with 432 candidates, which beat the earlier compact grid on validation MAE (0.487 vs 0.491). The search fits one model at a time, so a full run is slow. `SHOW_FEATURE_IMPORTANCE = True` displays her top-15 transformed-input importance table. These importances describe the fitted model, not causal effects.

All models are tuned with three expanding validation folds on the 9,405 training movies released before November 18, 2017. Every preprocessing step (imputation, encoding, scaling, polynomial terms, PCA, and dropping duplicate columns) is fit within each training fold. Validation MAE decides the features and settings. The 3,871 test movies are only used for the final scores.

## Current test results

These are the overlap-reviewed **Selected** versions. **Before overlap trim** preserves the previous selected pipeline separately in reports and app comparisons. Lower MAE/RMSE and higher R² are better.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Training-mean baseline | 0.612 | 0.775 | -0.073 |
| Linear family — OLS | 0.550 | 0.693 | 0.140 |
| Linear family — Ridge | 0.498 | 0.639 | 0.268 |
| Linear family — Lasso (selected) | 0.496 | 0.633 | 0.283 |
| Linear family — Elastic Net | 0.497 | 0.634 | 0.281 |
| Random Forest | 0.510 | 0.648 | 0.250 |
| Gradient Boosting | 0.503 | 0.641 | 0.264 |
| KNN + PCA | 0.538 | 0.685 | 0.160 |
| KNN | 0.529 | 0.673 | 0.189 |

Lasso, Ridge, and Elastic Net are nearly tied, and Gradient Boosting is close behind. Plain OLS does noticeably worse than its regularized versions, likely because the penalties help with the overlapping predictors. Every model beats the training-mean baseline.


## Overlap review and interpretation

## Overlap review

Some predictors, such as genre count and genre or the different director counts, overlap. Each notebook tries dropping genre count first, then removes overlapping director counts one step at a time, retuning the model each time. We keep the simpler version if its validation MAE is within 0.002 of the best candidate. That cutoff is a judgment call, not a statistical test for equivalence. Any remaining high VIFs are reported, not removed automatically.

See the [diagnostics guide](../DIAGNOSTICS.md) for before-and-after predictor counts, VIFs, validation scores, test scores, and exclusions. The diagnostics explain what findings mean and what to try next. 

See the [codebook](../../docs/CODEBOOK.md) for which variables are excluded and how missing values and histories are handled. We looked at the test results more than once, so treat them as exploratory.

## Notebook layout

Each notebook has five sections: setup and controls, the model, validation and tuning, final results, and diagnostics. Shared code for data checks, folds, scoring, and saving reports lives in [model_workflow.py](../helpers/model_workflow.py). By default, a notebook shows the baseline and selected results, one main plot, and short diagnostics. Set `SHOW_EXTRA_COMPARISONS`, `SHOW_COEFFICIENTS`, or `SHOW_DIAGNOSTIC_DETAILS` to `True` for more tables.

The last cell saves a report that the [model visualizations](../../data_visualization/model_visualizations.ipynb) notebook and the app read. The linear notebook saves all four variants and the winner together in `linear_model.json`. After changing a model, rerun its notebook, refresh the visualizations, and rebuild the app artifacts if the app's model changed. The director-history experiment has [its own notebook](../../data_visualization/history_feature_comparison.ipynb).