# Viewer-rating experiments

Target: TMDB `vote_average`, on a 0–10 scale. The current cohort includes movies without usable financial outcomes. The [shared evaluation assumptions](README.md#evaluation-assumptions) apply throughout.

Unless explicitly labeled test, numerical results below are mean validation scores. An original-to-selected comparison includes multiple changes and is not a controlled experiment on one setting.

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

The [recorded search comparison](../../modeling/rating_models/README.md) reports approximately 0.491 validation MAE for the earlier compact grid and 0.487 for the 432-setting grid. The expanded grid was retained. Its exact pre-overlap reference MAE is 0.486360; the leaner selected model has MAE 0.487218.

The expansion comparison is a recorded development result. The current report stores the active grid, not a complete candidate-by-candidate archive of both historical searches. It is distinct from the original all-feature model's MAE of 0.489300.

## R3. Overlap-removal experiments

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

The [PCA notebook](../../modeling/rating_models/knn_pca.ipynb) clones the original pipeline and compares retaining PCA versus bypassing it, using the same features, original settings, and three validation folds.

| Version | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Without PCA | 0.5543 | 0.7117 | 0.2193 |
| With PCA | 0.5583 | 0.7169 | 0.2076 |

Interpretation: PCA slightly worsened prediction quality in this paired comparison. Both modeling approaches remain documented. This comparison is distinct from the independently tuned plain-KNN notebook, which has different feature presets and its own search.

## R5. All-director-history ablation

The [history notebook](../../data_visualization/history_feature_comparison.ipynb) compares Lasso with and without all nine director-history fields. Both arms retune the same grid independently, using three outer and three inner chronological folds within the training period. The [tracked fold records](../../data_visualization/director_history_results.json) preserve the evidence.

| History inputs | Mean outer-validation MAE |
|---|---:|
| Without director history | 0.518953 |
| With all director history | 0.518180 |

Interpretation: the average MAE reduction is about 0.000773 rating points. This small predictive difference does not demonstrate statistical significance or a causal effect. These outer-fold estimates are not directly interchangeable with the main model's three-fold selection score, because the models are retuned within each outer window.

## Evidence and limitations

Current original, settings-only, before-trim, and selected results are in [packaged comparisons](../../app/artifacts/comparisons.json); the linear family's four variants are nested under `rating/linear_model`. Full local reports additionally retain per-movie predictions and fold results. No new training was performed to write this log. Earlier ratings based on a financially restricted cohort should not be compared directly with this expanded cohort.
