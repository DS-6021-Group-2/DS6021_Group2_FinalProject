# Predicting financial performance

**Target:** `success` in [model_data_success.csv](../../data/model_data_success.csv), with 6,919 financially eligible movies.

| Code | Category | Revenue / production budget | Movies |
|---|---|---|---:|
| 0 | Bust | ≤ 1 | 2,475 |
| 1 | Moderate success | > 1 and < 2.5 | 1,940 |
| 2 | Hit | ≥ 2.5 | 2,504 |

Movies with missing finances aren't included. The categories compare revenue to budget and do not measure profit. The director success features count the share of a director's earlier films that were hits, not an average of the category codes.

## Models

- [Logistic regression](logistic_regression.ipynb): regularized three-class linear classifier; used in the app.
- [Random Forest](random_forest.ipynb): averaged classification trees.
- [Gradient Boosting](gradient_boosting.ipynb): sequential trees.
- [KNN + PCA](knn_pca.ipynb): classification by neighboring movies after dimensionality reduction; includes a no-PCA validation comparison.
- [KNN](knn.ipynb): plain KNN with the same encoding, scaling, neighbor/weight candidates and chronological evaluation, without PCA.

Use the project Python environment, run from this folder, and Run All. No classifier notebook modifies dataset CSVs.

## Tune near the top

| Control | Purpose |
|---|---|
| `MODEL_SETTINGS` | Fixed original reference settings. |
| `PARAM_GRID` | Candidate estimator/PCA settings. |
| `FEATURE_GROUPS_TO_COMPARE` | Movie characteristics, then director, actor and company/franchise histories. |
| `THRESHOLDS`, `MIN_VALIDATION_PRECISION` | Candidate hit thresholds and the mean validation hit precision requirement (0.70). |
| `SHOW_DIAGNOSTIC_DETAILS` | False: plain-English diagnostics; True: all technical tables. |

Gradient Boosting uses a compact grid. The expanded 54-candidate grid was evaluated under this three-class workflow and the shared 70% validation hit-precision goal, and did not beat the compact grid on validation hit F1. The older binary results are not reused.

Train before **November 18, 2017** (5,535 movies); test on or after it (1,384). Three expanding chronological folds stay inside training. Preprocessing is fitted anew within each fold. Current ratings/financial labels, IDs, revenue and revenue-to-budget ratio are excluded from predictors; log budget is allowed.

The logistic regression grid covers C, class weights, and the L1/L2 mix (using the SAGA solver, up to 10,000 iterations). The Random Forest grid covers depth, leaf size, feature sampling, class weights, and split criterion. Each notebook can also exclude predictors or change the reference category for categorical variables. The 70% precision goal and hit F1 objective are defined once in [project_policy.py](../helpers/project_policy.py), so every model uses the same rule.

## How a label is selected

Each model predicts a probability for all three categories. A movie is labeled Hit if its hit probability is at least the chosen threshold. Otherwise it gets whichever of Bust or Moderate success is more likely. The threshold only changes the label, not the probabilities.

Selection happens in two steps. First, each model's settings are tuned using the plain "most likely category" rule and scored by hit F1. Then we keep only the feature, setting, and threshold combinations whose hit precision averages at least 70% across the validation folds, and pick the one with the highest hit F1. If none reach 70%, the notebook keeps the original reference settings and flags the result. The reference versions use a 0.50 threshold. Reaching 70% in validation does not guarantee it on the test set, as no model reached it there.


## Read these results together

- **Macro F1:** equally weights Bust, Moderate and Hit F1.
- **Balanced accuracy:** average of the three recalls.
- **Moderate recall:** how many actual moderate movies are found.
- **Hit precision / recall / F1:** quality and coverage of predicted hits.
- **ROC AUC:** Hit vs rest; **Multiclass ROC AUC:** macro average of three one-vs-rest AUCs.
- **3×3 confusion matrix:** which categories get confused.

Former binary scores cannot be compared directly with this three-class experiment. See the saved notebook tables or the app for current results. Diagnostics explain each finding and suggest candidate experiments in [the guide](../DIAGNOSTICS.md). Test results remain exploratory after repeated inspection; use training validation for further changes.


## Overlap review

Overlap review now tests predefined genre/history trims inside training validation, retuning existing candidate settings. Top controls set the preset and tolerance options. **Before overlap trim** preserves the previous selected model; **Selected** includes the final review. See the [diagnostics guide](../DIAGNOSTICS.md) for rules and before/after results. Dataset columns are unchanged.


## KNN Results
Plain KNN and KNN + PCA each pick their own features and settings, so the table below compares the two full approaches, not PCA's effect alone. For that, see the fixed-settings ablation in the PCA notebook.


| Selected model; same 1,384 test movies | Macro F1 | Moderate recall | Hit precision | Hit recall | Hit F1 |
|---|---:|---:|---:|---:|---:|
| KNN | 0.405 | 25.0% | 55.9% | 26.9% | 0.364 |
| KNN + PCA | 0.412 | 28.2% | 56.1% | 25.3% | 0.348 |


Plain KNN has a slightly higher hit F1, and PCA does a little better on macro F1 and moderate recall. Neither reaches 70% hit precision on the test set.

## Notebook layout

Each notebook has five sections: setup and controls, the model, validation and tuning, final results, and diagnostics. Shared code for data checks, folds, scoring, and saving reports lives in [model_workflow.py](../helpers/model_workflow.py). By default, a notebook shows the baseline and selected results, one main plot, and short diagnostics. Set `SHOW_EXTRA_COMPARISONS`, `SHOW_COEFFICIENTS`, or `SHOW_DIAGNOSTIC_DETAILS` to `True` for more tables. KNN includes a short validation comparison with and without PCA. KNN + PCA also includes a short validation comparison with and without PCA.

The last cell saves a report that the [model visualizations](../../data_visualization/model_visualizations.ipynb) notebook and the app read. After changing a model, rerun its notebook, refresh the visualizations, and rebuild the app artifacts if the app's model changed. The director-history experiment has [its own notebook](../../data_visualization/history_feature_comparison.ipynb).

