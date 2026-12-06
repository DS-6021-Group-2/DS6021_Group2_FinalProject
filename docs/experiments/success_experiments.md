# Financial-success experiments: final three-class outcome

Target: `success`, where **0 = Bust** (revenue/budget ≤ 1), **1 = Moderate success** (1 < ratio < 2.5), and **2 = Hit** (ratio ≥ 2.5). Only financially eligible movies are included. These ratios describe reported revenue relative to production budget, not audited profit.

The [shared evaluation setup](README.md#how-models-were-compared) applies. Scores here are mean training-period validation scores unless labeled test. Earlier two-class experiments are documented [separately](historical_binary_experiments.md).

## S1. Settings, feature-group, and hit-threshold comparisons

All five classifiers compare movie characteristics, then director history, actor history, and all features. Settings searches use the same three chronological folds. Thresholds 0.30–0.90 in steps of 0.05 are evaluated in the feature/settings selection and overlap workflow. A Hit requires its probability to reach the threshold; otherwise the larger Bust or Moderate probability determines the label.

| Model and executable source | Settings compared | Grid combinations |
|---|---|---:|
| [Logistic regression](../../modeling/success_models/logistic_regression.ipynb) | C 0.001–100; unweighted/balanced classes; L1 ratios 0, 0.5, 1 | 36 |
| [Random forest](../../modeling/success_models/random_forest.ipynb) | Depth 6, 12, unrestricted; minimum leaf size 5/10/25/50; feature sampling sqrt/0.5; class weights; Gini/entropy | 96 |
| [Gradient boosting](../../modeling/success_models/gradient_boosting.ipynb) | Trees 100/150; depth 2/3 | 4 |
| [KNN](../../modeling/success_models/knn.ipynb) | Neighbors 15/35/75; uniform/distance weights | 6 |
| [KNN + PCA](../../modeling/success_models/knn_pca.ipynb) | Retain 80%/95% input variance; neighbors 15/35/75; uniform/distance weights | 12 |

Grid counts exclude the additional fits across folds, feature groups, thresholds, and overlap trials. The shared workflow first searches settings on full inputs, then compares original and search-selected settings across feature groups and thresholds, followed by overlap review. It is a bounded search, not every possible setting-by-feature combination.

| Model | Original hit precision | Original hit F1 | Selected hit precision | Selected hit F1 | Selected threshold |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 60.17% | 0.4087 | 70.07% | 0.1687 | 0.65 |
| Random forest | 72.73% | 0.1836 | 70.17% | 0.2087 | 0.50 |
| Gradient boosting | 60.59% | 0.3524 | 70.02% | 0.2453 | 0.55 |
| KNN | 61.09% | 0.2541 | 71.37% | 0.1751 | 0.50 |
| KNN + PCA | 60.45% | 0.2488 | 71.88% | 0.1852 | 0.50 |

Decision: retain each selected candidate under the common precision requirement and overlap guards. Selection prioritizes F1 among qualifying candidates, not unrestricted F1. Consequently, several selected models have lower F1 than their original versions. Original-to-selected differences include feature and setting changes as well as thresholds; they do not isolate the threshold effect.

The app serves logistic regression with L2 regularization, C = 1, and a 0.65 Hit threshold, as recorded in the [artifact manifest](../../app/artifacts/manifest.json). Its selected feature group is movie characteristics. This is not a claim that logistic regression has the highest validation hit F1 among all families.

## S2. Feature groups at original settings and threshold 0.50

These saved fold means provide additional context for the feature comparisons. They use the same settings and threshold within each model, before the final selection and overlap review.

| Feature group | Logistic ROC AUC | Logistic hit F1 | Random forest ROC AUC | Random forest hit F1 |
|---|---:|---:|---:|---:|
| Movie characteristics | 0.6616 | 0.3455 | 0.6573 | 0.1851 |
| + Director history | 0.6729 | 0.4018 | 0.6565 | 0.1749 |
| + Actor history | 0.6732 | 0.4072 | 0.6568 | 0.1867 |
| All features | 0.6736 | 0.4087 | 0.6539 | 0.1836 |

Interpretation: adding histories improved logistic ranking and F1 under the original settings, while differences were small for random forest. This does not override the final precision-constrained selection, which compares other thresholds and settings as well. It also does not establish a causal effect of history.

## S3. Expanded gradient boosting search

The [success modeling guide](../../modeling/success_models/README.md) records that an expanded 54-setting grid was evaluated under the three-class workflow and the 70% precision goal. It did not beat the compact grid on validation hit F1, so the compact grid was retained.

The current report preserves the active grid and its results. A complete per-candidate table for the rejected expanded run is not retained in the current packaged report; no additional numerical result is inferred here.

## S4. Overlapping-predictor experiments

Predefined trims are evaluated within the training folds. A candidate must meet the 70% precision floor and stay within 0.01 macro F1 of the reference. Among eligible trims, the rule prefers fewer predictors within 0.005 hit F1 of the best eligible candidate.

| Model | Raw predictors before → after | Validation hit precision before → after | Validation hit F1 before → after |
|---|---:|---:|---:|
| Logistic regression | 25 → 25 | 70.07% → 70.07% | 0.1687 → 0.1687 |
| Random forest | 32 → 30 | 73.41% → 70.17% | 0.1867 → 0.2087 |
| Gradient boosting | 38 → 33 | 70.16% → 70.02% | 0.2448 → 0.2453 |
| KNN | 40 → 37 | 86.81% → 71.37% | 0.1267 → 0.1751 |
| KNN + PCA | 40 → 37 | 75.56% → 71.88% | 0.1852 → 0.1852 |

Decision: retain the original reference for logistic regression; the tested trims did not justify a change. Retain leaner versions for the other models under the documented guards. These trials can also change settings or thresholds, so their effects are not purely the effect of deleting columns.

## S5. Fixed-settings KNN comparison with and without PCA

The [PCA notebook](../../modeling/success_models/knn_pca.ipynb) compares the original pipeline with PCA retained or bypassed, using the same features, settings, and chronological folds.

| Version | Validation macro F1 | Validation hit precision | Validation hit F1 |
|---|---:|---:|---:|
| Without PCA | 0.3603 | 61.09% | 0.2541 |
| With PCA | 0.3618 | 60.45% | 0.2488 |

Interpretation: PCA slightly improved macro F1 but reduced hit precision and hit F1 in this paired comparison. Both approaches remain documented. This comparison is separate from independently tuning the plain-KNN and PCA notebooks.

## S6. All-director-history ablation

The [shared history experiment](../../data_visualization/history_feature_comparison.ipynb) independently retunes logistic models with and without all nine director-history fields. Three outer and three inner chronological folds use the original training period only.

| History inputs | Mean outer-validation macro F1 | Mean outer-validation hit F1 |
|---|---:|---:|
| Without director history | 0.3743 | 0.2585 |
| With all director history | 0.3874 | 0.2834 |

Interpretation: history improved both average F1 measures in this experiment. However, each arm met the inner precision goal in only one of three outer windows. The infeasible windows retained the reference rather than claiming the requirement was met. These results are recorded in [director_history_results.json](../../data_visualization/director_history_results.json); they do not show that histories cause success and are not the main model's final test scores.

## Test results are reported separately

All selected models met the precision requirement during validation. None achieved 70% Hit precision on the later test movies: logistic 64.7%, random forest 57.4%, gradient boosting 59.0%, KNN 55.9%, and KNN + PCA 56.1%. This difference documents limited generalization of the validation goal.

The always-Hit baseline has test Hit recall 100% and Hit F1 about 0.511, but Hit precision and accuracy only 34.3% and macro F1 about 0.170. The selected classifiers improve precision, accuracy, and macro F1 over that baseline; they do not improve its Hit F1. Keep this tradeoff visible.

## Sources

[Packaged comparisons](../../app/artifacts/comparisons.json) retain all current versions and overlap summaries. Local reports in `data_visualization/results/success/` additionally supply the original feature-group fold records. [model_workflow.py](../../modeling/helpers/model_workflow.py) contains the executable selection process, and [project_policy.py](../../modeling/helpers/project_policy.py) defines the common goals. No project models were retrained to write this log.
