# Modeling guide

There are **two different prediction tasks**. Choose the folder that matches your target.

| Task | Target | Dataset | Start with |
|---|---|---|---|
| Predict a viewer rating | `vote_average` | `model_data_rating.csv` — 13,276 movies | [Linear models](rating_models/linear_model.ipynb) |
| Predict bust / moderate / hit | `success` (0, 1, 2) | `model_data_success.csv` — 6,919 movies | [Logistic regression](success_models/logistic_regression.ipynb) |

Use the project Python environment, run each notebook from its own subfolder, and run cells from top to bottom. 

## Five-section notebooks

The tracked [experiment logs](../docs/experiments/README.md) preserve validation comparisons and decision explanations, including historical binary experiments removed from the shorter notebooks.

Every model now uses the same layout:

1. **Setup and controls:** edit model/search settings and optional output switches.
2. **Model:** visible preprocessing and estimator definition.
3. **Validation and tuning:** one shared call handles settings, features, thresholds and overlap review.
4. **Final results:** baseline versus selected training/test scores and one main plot. KNN also shows one short PCA/no-PCA validation comparison.
5. **Diagnostics:** brief safeguards, before/after VIF, limitations and report export.

Shared code for folds, scoring, and saving reports lives in [model_workflow.py](helpers/model_workflow.py), but each model is still defined in its own notebook. Every version of each model (original, settings-only, before overlap trim, and selected) is saved in the reports and shown in the app.

| Top switch | Default | Shows |
|---|---|---|
| `SHOW_EXTRA_COMPARISONS` | False | Intermediate models, candidate details and rating goal checks. |
| `SHOW_COEFFICIENTS` | False | Largest coefficients for linear/logistic estimators. |
| `SHOW_DIAGNOSTIC_DETAILS` | False | Full diagnostic tables. |

The repeated director-rating-history experiment is now one [shared notebook](../data_visualization/history_feature_comparison.ipynb). All-model charts remain in [model visualizations](../data_visualization/model_visualizations.ipynb). See the [rating](rating_models/README.md) or [success](success_models/README.md) guide for model details.

## How we compare models

Train on movies released **before November 18, 2017** and test on movies released on or after that date.

| Dataset | Training movies | Test movies |
|---|---:|---:|
| Ratings | 9,405 | 3,871 |
| Success | 5,535 | 1,384 |

Settings and features are selected using three earlier-to-later validation splits **inside the training data**. Missing-value filling, encoding, and scaling are learned from training rows only. Current-movie targets and identifiers are excluded from predictors.

**Ratings:** prefer lower MAE. **Success:** require at least 70% mean validation hit precision, then compare hit F1; also report three-class macro F1 and moderate recall. The success guide explains the trade-off.

Rating results from before we expanded the rating dataset used different test movies and should not be compared with the current ones.

After changing settings, Run All. The final cell refreshes local reports for [model_visualizations.ipynb](../data_visualization/model_visualizations.ipynb). This combines graphs for every model; see the [visualization guide](../data_visualization/README.md).

## Diagnostics

Every notebook includes training-matrix multicollinearity checks and model-appropriate quality checks before report export. See the [diagnostics guide](DIAGNOSTICS.md) for VIF, numerical stability, leakage safeguards, residuals, class balance, probability quality, and interpretation limits. These checks do not change models automatically.

Each notebook also tests dropping overlapping genre and director-history predictors, retuning the model each time. Reports include both the **Selected** model and the **Before overlap trim** model. The [diagnostics guide](DIAGNOSTICS.md) has the rules and before-and-after results.

## Model notes

The rating [linear notebook](rating_models/linear_model.ipynb) fits OLS, Ridge, Lasso, and Elastic Net together. Edit their grids in `LINEAR_VARIANTS`, and the one with the lowest validation MAE is selected. All four are kept in the report, the charts, and the app. That gives five rating notebooks and five success notebooks in total.

The larger gradient boosting grids were tested for both tasks. The 432-candidate grid won for ratings and is used there. For success, the smaller grid beat the 54-candidate grid on validation hit F1. The subfolder guides have details.

The [director-history experiment](../data_visualization/history_feature_comparison.ipynb) tests whether the nine director-history features help Lasso and the logistic model, using only training data. Charts comparing every model are in [model visualizations](../data_visualization/model_visualizations.ipynb).

## Shared code and checks

Dates, folds, and the goals each task is scored on are defined once in [project_policy.py](helpers/project_policy.py), and every notebook imports them. Changing a model's search settings can't accidentally change what it's optimizing for. Other shared code is in [helpers/](helpers/README.md).

To check the workflow, run these from the repo root:

    python tests/verify_model_workflow.py
    python tests/verify_project_consistency.py --artifacts

The first checks that validation folds don't overlap on dates, that bad inputs are rejected, and that changing test outcomes can't affect model selection or predictions. The second checks that every notebook uses the shared goals. More checks are in [tests/](../tests/README.md).
