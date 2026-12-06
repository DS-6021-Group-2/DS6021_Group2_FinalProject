# Viewer-rating experiments

Target: TMDB `vote_average`, on a 0–10 scale. The current cohort includes movies without usable financial outcomes. The [shared evaluation setup](README.md#how-models-were-compared) applies throughout.

Unless explicitly labeled test, numerical results below are mean validation scores. An original-to-selected comparison includes multiple changes and is not a controlled experiment on one setting.

## Source notebooks by model

The current notebooks run the searches used in the final workflow. The earlier versions preserve the longer experiments and explanations from before the notebooks were shortened. Their scores may use different settings or movie cohorts; they are development records, not substitutes for the final results below.

| Rating setup | Current source notebook | Earlier experiment source |
|---|---|---|
| Linear regression, with Ridge, Lasso, and Elastic Net variants | [linear_model.ipynb](../../modeling/rating_models/linear_model.ipynb) | Separate [OLS](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/linear_model.ipynb), [Ridge](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/ridge_model.ipynb), [Lasso](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/lasso_model.ipynb), and [Elastic Net](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/elastic_net_model.ipynb) notebooks at `78a0f6a`: settings, feature groups, and model-specific checks. |
| Random forest | [random_forest.ipynb](../../modeling/rating_models/random_forest.ipynb) | [Notebook at 78a0f6a](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/random_forest.ipynb): tuning, feature groups, and earlier director-rating-history comparison. |
| Gradient boosting | [gradient_boosting.ipynb](../../modeling/rating_models/gradient_boosting.ipynb) | [Notebook at 42ac464](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/42ac464/Modeling_scripts/rating_models/gradient_boosting.ipynb): expanded settings search, feature groups, and history comparison. |
| KNN | [knn.ipynb](../../modeling/rating_models/knn.ipynb) | [Initial notebook at a29d2be](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/a29d2be/Modeling_scripts/rating_models/knn.ipynb) and [PCA comparison added at 2e93203](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/2e93203/Modeling_scripts/rating_models/knn.ipynb). |
| KNN + PCA | [knn_pca.ipynb](../../modeling/rating_models/knn_pca.ipynb) | [Notebook at 78a0f6a](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/rating_models/knn_pca.ipynb): neighbor/PCA tuning, feature groups, and a paired no-PCA comparison. |

In each current notebook, **Setup and controls** defines the comparisons and **Validation and tuning** runs them. The shared implementation is in [model_workflow.py](../../modeling/helpers/model_workflow.py). Model reports are identified by `rating/linear_model`, `rating/random_forest`, `rating/gradient_boosting`, `rating/knn`, and `rating/knn_pca` in [comparisons.json](../../app/artifacts/comparisons.json); all four linear variants are nested in the linear-family entry.

## R1. Settings and feature selection across regression methods

Each method compares its settings and feature groups on the same three chronological validation folds. Linear models compare movie characteristics, then director history, actor history, and all features. Plain KNN also compares compact feature presets. The number of settings below counts grid combinations, not all fits across folds, groups, and overlap trials.

| Method and executable source | Settings compared | Grid combinations | Original validation MAE | Selected validation MAE |
|---|---|---:|---:|---:|
| [OLS](../../modeling/rating_models/linear_model.ipynb) | Degree 1/2; missing-value indicators off/on | 4 | 0.521887 | 0.517508 |
| [Ridge](../../modeling/rating_models/linear_model.ipynb) | Alpha 0.01–10,000; degree 1/2; missing-value indicators | 28 | 0.520868 | 0.507722 |
| [Lasso](../../modeling/rating_models/linear_model.ipynb) | Alpha 0.001, 0.003, 0.01, 0.03, 0.1; degree 1/2 | 10 | 0.524381 | 0.506135 |
| [Elastic Net](../../modeling/rating_models/linear_model.ipynb) | Same alpha/degree choices; L1 ratios 0.05, 0.2, 0.5, 0.8 | 40 | 0.520080 | 0.506219 |
| [Random forest](../../modeling/rating_models/random_forest.ipynb) | Depth 6, 12, unrestricted; minimum leaf size 3, 10, 25 | 9 | 0.493508 | 0.493941 |
| [Gradient boosting](../../modeling/rating_models/gradient_boosting.ipynb) | Trees 100–500; learning rate 0.01–0.1; depth 2/3/4; leaf size 5/10/20; subsampling 0.7/0.85/1.0 | 432 | 0.489300 | 0.487218 |
| [KNN](../../modeling/rating_models/knn.ipynb) | Neighbors 5–100; uniform/distance weights; Manhattan/Euclidean distance | 36 | 0.549558 | 0.528563 |
| [KNN + PCA](../../modeling/rating_models/knn_pca.ipynb) | Retain 80%/95% input variance; neighbors 15/35/75; uniform/distance weights | 12 | 0.558346 | 0.553422 |

Decision: each notebook retains its validation-selected setup, subject to the overlap tolerances. Among the four linear variants, Lasso had the lowest validation MAE and became the app's rating estimator. Its degree-2 model uses alpha 0.003, as recorded in the [artifact manifest](../../app/artifacts/manifest.json). Lasso and Elastic Net differed by only about 0.000084 validation MAE; this does not establish a meaningful superiority of one method.

Gradient boosting had lower validation MAE than Lasso across model families. Lasso had the lowest reported later-test MAE (0.496323). These are different comparisons; the test result does not establish that Lasso won a validation search over every family.

## R2. Expanded gradient boosting search

**Sources:** [current gradient boosting notebook](../../modeling/rating_models/gradient_boosting.ipynb), [earlier expanded-search notebook](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/42ac464/Modeling_scripts/rating_models/gradient_boosting.ipynb), and [recorded search notes](../../modeling/rating_models/README.md).

The [recorded search comparison](../../modeling/rating_models/README.md) reports approximately 0.491 validation MAE for the earlier compact grid and 0.487 for the 432-setting grid. The expanded grid was retained. Its exact pre-overlap reference MAE is 0.486360; the leaner selected model has MAE 0.487218.

The expansion comparison is a recorded development result. The current report stores the active grid, not a complete candidate-by-candidate archive of both historical searches. It is distinct from the original all-feature model's MAE of 0.489300.

## R3. Overlap-removal experiments

**Sources:** each current model notebook above, [review_overlap](../../modeling/helpers/overlap_review.py), and the `overlap_review` records in [comparisons.json](../../app/artifacts/comparisons.json).

Candidate exclusions are predefined in [overlap_review.py](../../modeling/helpers/overlap_review.py). Every candidate is evaluated inside training-period validation; VIF is descriptive and does not automatically select deletions. The rule prefers fewer raw predictors within 0.002 MAE of the best candidate, with documented tie-breaking.

| Method | Raw predictors before → after | Validation MAE before → after |
|---|---:|---:|
| OLS | 36 → 31 | 0.517783 → 0.517508 |
| Ridge | 38 → 33 | 0.516889 → 0.507722 |
| Lasso | 38 → 33 | 0.508621 → 0.506135 |
| Elastic Net | 38 → 33 | 0.509347 → 0.506219 |
| Random forest | 40 → 35 | 0.492905 → 0.493941 |
| Gradient boosting | 36 → 31 | 0.486360 → 0.487218 |
| KNN | 40 → 35 | 0.532450 → 0.528563 |
| KNN + PCA | 38 → 33 | 0.554493 → 0.553422 |

Decision: retain the selected leaner candidates. Random forest and gradient boosting accepted small MAE increases within the tolerance. These trials can also compare settings, so improvements are not attributable solely to removing predictors. The raw predictor counts differ from transformed input counts after encoding, polynomial terms, or PCA.

## R4. Fixed-settings KNN comparison with and without PCA

**Sources:** [knn_pca.ipynb](../../modeling/rating_models/knn_pca.ipynb) and the `show_pca_comparison` function in [model_workflow.py](../../modeling/helpers/model_workflow.py).

The [PCA notebook](../../modeling/rating_models/knn_pca.ipynb) clones the original pipeline and compares retaining PCA versus bypassing it, using the same features, original settings, and three validation folds.

| Version | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Without PCA | 0.5543 | 0.7117 | 0.2193 |
| With PCA | 0.5583 | 0.7169 | 0.2076 |

Interpretation: PCA slightly worsened prediction quality in this paired comparison. Both modeling approaches remain documented. This comparison is distinct from the independently tuned plain-KNN notebook, which has different feature presets and its own search.

## R5. All-director-history ablation

**Sources:** [history_feature_comparison.ipynb](../../data_visualization/history_feature_comparison.ipynb), [director_history_comparison.py](../../modeling/helpers/director_history_comparison.py), and [saved fold results](../../data_visualization/director_history_results.json).

The [history notebook](../../data_visualization/history_feature_comparison.ipynb) compares Lasso with and without all nine director-history fields. Both arms retune the same grid independently, using three outer and three inner chronological folds within the training period. The [tracked fold records](../../data_visualization/director_history_results.json) preserve the evidence.

| History inputs | Mean outer-validation MAE |
|---|---:|
| Without director history | 0.518953 |
| With all director history | 0.518180 |

Interpretation: the average MAE reduction is about 0.000773 rating points. This small predictive difference does not demonstrate statistical significance or a causal effect. These outer-fold estimates are not directly interchangeable with the main model's three-fold selection score, because the models are retuned within each outer window.

## Evidence and limitations

Current original, settings-only, before-trim, and selected results are in [packaged comparisons](../../app/artifacts/comparisons.json); the linear family's four variants are nested under `rating/linear_model`. Full local reports additionally retain per-movie predictions and fold results. No new training was performed to write this log. Earlier ratings based on a financially restricted cohort should not be compared directly with this expanded cohort.
