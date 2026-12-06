# Financial-success experiments: final three-class outcome

Target: `success`, where **0 = Bust** (revenue/budget ≤ 1), **1 = Moderate success** (1 < ratio < 2.5), and **2 = Hit** (ratio ≥ 2.5). Only financially eligible movies are included. These ratios describe reported revenue relative to production budget, not audited profit.

The [shared evaluation setup](README.md#how-models-were-compared) applies. Scores in the current-model sections are mean training-period validation scores unless labeled test. Earlier two-class experiments are preserved [at the end of this log](#earlier-binary-experiments).

## Source notebooks by model

Current notebooks run the final three-class workflow. Earlier versions preserve the original experiments and decision explanations. The earlier logistic, random forest, gradient boosting, and KNN + PCA sources below used binary outcomes and must not be read as final three-class results.

| Financial-success setup | Current source notebook | Earlier experiment source |
|---|---|---|
| Logistic regression | [logistic_regression.ipynb](../../modeling/success_models/logistic_regression.ipynb) | [Notebook at b616ff0](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/b616ff0/Modeling_scripts/success_models/logistic_regression.ipynb): regularization, precision requirements, thresholds, three/five folds, predictor lists, and written decisions. |
| Random forest | [random_forest.ipynb](../../modeling/success_models/random_forest.ipynb) | [Notebook at 8bbb72e](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/8bbb72e/Modeling_scripts/success_models/random_forest.ipynb): expanded grid, tree-growth limits, split criterion, 33/38 predictors, thresholds, and written decisions. |
| Gradient boosting | [gradient_boosting.ipynb](../../modeling/success_models/gradient_boosting.ipynb) | [Notebook at 42ac464](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/42ac464/Modeling_scripts/success_models/gradient_boosting.ipynb): settings, feature groups, precision requirements, and thresholds. |
| KNN | [knn.ipynb](../../modeling/success_models/knn.ipynb) | [Three-class notebook added at 94236ef](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/94236ef/Modeling_scripts/success_models/knn.ipynb): the plain-KNN addition already uses the five-section shared workflow; it is not a longer archived binary notebook. |
| KNN + PCA | [knn_pca.ipynb](../../modeling/success_models/knn_pca.ipynb) | [Notebook at 78a0f6a](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/78a0f6a/Modeling_scripts/success_models/knn_pca.ipynb): neighbor/PCA tuning, feature groups, precision requirements, thresholds, and a no-PCA comparison. |

In each current notebook, **Setup and controls** defines the search and **Validation and tuning** runs it. Shared code is in [model_workflow.py](../../modeling/helpers/model_workflow.py). Saved model entries in [comparisons.json](../../app/artifacts/comparisons.json) are `success/logistic_regression`, `success/random_forest`, `success/gradient_boosting`, `success/knn`, and `success/knn_pca`.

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

**Sources:** [logistic_regression.ipynb](../../modeling/success_models/logistic_regression.ipynb), [random_forest.ipynb](../../modeling/success_models/random_forest.ipynb), and their local reports' `feature_fold_results` in `data_visualization/results/success/`.

These saved fold means provide additional context for the feature comparisons. They use the same settings and threshold within each model, before the final selection and overlap review.

| Feature group | Logistic ROC AUC | Logistic hit F1 | Random forest ROC AUC | Random forest hit F1 |
|---|---:|---:|---:|---:|
| Movie characteristics | 0.6616 | 0.3455 | 0.6573 | 0.1851 |
| + Director history | 0.6729 | 0.4018 | 0.6565 | 0.1749 |
| + Actor history | 0.6732 | 0.4072 | 0.6568 | 0.1867 |
| All features | 0.6736 | 0.4087 | 0.6539 | 0.1836 |

Interpretation: adding histories improved logistic ranking and F1 under the original settings, while differences were small for random forest. This does not override the final precision-constrained selection, which compares other thresholds and settings as well. It also does not establish a causal effect of history.

## S3. Expanded gradient boosting search

**Sources:** [current gradient boosting notebook](../../modeling/success_models/gradient_boosting.ipynb) and [three-class search notes](../../modeling/success_models/README.md). The archived binary notebook above documents an earlier development stage, not this three-class comparison.

The [success modeling guide](../../modeling/success_models/README.md) records that an expanded 54-setting grid was evaluated under the three-class workflow and the 70% precision goal. It did not beat the compact grid on validation hit F1, so the compact grid was retained.

The current report preserves the active grid and its results. A complete per-candidate table for the rejected expanded run is not retained in the current packaged report; no additional numerical result is inferred here.

## S4. Overlapping-predictor experiments

**Sources:** each current model notebook above, [review_overlap](../../modeling/helpers/overlap_review.py), and the `overlap_review` records in [comparisons.json](../../app/artifacts/comparisons.json).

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

**Sources:** [knn_pca.ipynb](../../modeling/success_models/knn_pca.ipynb) and the `show_pca_comparison` function in [model_workflow.py](../../modeling/helpers/model_workflow.py).

The [PCA notebook](../../modeling/success_models/knn_pca.ipynb) compares the original pipeline with PCA retained or bypassed, using the same features, settings, and chronological folds.

| Version | Validation macro F1 | Validation hit precision | Validation hit F1 |
|---|---:|---:|---:|
| Without PCA | 0.3603 | 61.09% | 0.2541 |
| With PCA | 0.3618 | 60.45% | 0.2488 |

Interpretation: PCA slightly improved macro F1 but reduced hit precision and hit F1 in this paired comparison. Both approaches remain documented. This comparison is separate from independently tuning the plain-KNN and PCA notebooks.

## S6. All-director-history ablation

**Sources:** [history_feature_comparison.ipynb](../../data_visualization/history_feature_comparison.ipynb), [director_history_comparison.py](../../modeling/helpers/director_history_comparison.py), and [saved fold results](../../data_visualization/director_history_results.json).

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

## Earlier binary experiments

These are development experiments from before Moderate success became a separate outcome. The earlier labels were **1 = Hit** (revenue/budget ≥ 2.5) and **0 = Non-hit**, then called Bust (ratio < 2.5). The old zero class therefore included movies that are Moderate success in the final project. Do not present these values as final three-class results.

The records below are recovered from saved notebook outputs and written experiment logs, not newly rerun results. They preserve model-specific comparisons and explanations removed from the condensed notebooks. They are historical evidence, not justification for claiming that every experiment was rerun after the outcome changed.

### H1. Logistic regression

Source: [saved notebook at commit b616ff0](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/b616ff0/Modeling_scripts/success_models/logistic_regression.ipynb). The dated financial dataset and earlier predictor exclusions belong to this version.

| Experiment | Comparison and recorded validation evidence | Historical decision and reason |
|---|---|---|
| Predictor exclusions | Removed `release_year`, `n_genres`, and `backfill_unavailable`; the notebook documents design reasons, not a separate score comparison. | Exclude out-of-training-range release year, redundant genre count, and the sparse availability flag. |
| Correlated predictor lists | 37 predictors versus two alternative 33-predictor lists. Mean ROC AUC was about 0.673, 0.674, and 0.674. | Retain a smaller, less redundant list. The validation scores did not clearly distinguish which member of each correlated pair to keep. |
| Regularization and settings | 36 combinations of C, class weighting, and penalty mix. Best reported ROC AUC was approximately 0.6745 at C = 10, balanced weights, and Elastic Net. Leading penalty types tied at the reported precision. | Pass the search winner to the feature/threshold comparison. It was not automatically the final model. Rounded ties do not prove statistical equivalence. |
| Always-Hit reference | Validation Hit F1 approximately 0.547. | Keep as a reference: the precision-constrained choice may have lower F1 while improving precision. |
| Feature groups and thresholds | Four feature groups × two settings configurations × 13 thresholds = 104 candidates; 28 met the 70% precision requirement. The selected candidate used director history, initial L2 settings (C = 1), and threshold 0.65: precision 70.23%, recall 12.08%, F1 0.2052. | Retain the highest-F1 qualifying candidate. The choice led narrowly and varied across folds. |
| Higher Hit threshold | For the same group/settings, threshold 0.70 gave approximately 72.0% precision, 8.2% recall, and F1 0.146, versus approximately 70.2%, 12.1%, and 0.205 at threshold 0.65. | Retain 0.65 to find more hits while meeting the requirement. |
| Lower precision requirement | Reuse the same validation scores with a 60% precision floor. Of 104 candidates, 55 qualified. The alternative used all features, initial settings, and threshold 0.50: precision 60.17%, recall 31.07%, F1 0.4085. | Keep 70% as the shared project requirement. The comparison shows that a less restrictive goal could substantially increase recall/F1; it does not establish that 70% is universally optimal. |
| Three versus five folds | Three folds: precision 70.23%, recall 12.08%, F1 0.2052. Five folds: 70.26%, 11.96%, 0.2028. Both selected the same final group, settings, and threshold. The smallest training set fell from 1,329 to 882 movies; the smallest validation block fell from 1,384 to 905. | Retain three folds. Five folds did not change the selected setup and produced smaller initial windows. This was a logistic experiment, not a repeated five-fold test for every model. |
| Cumulative history groups | Original-setting ROC AUC: movie characteristics 0.6612; + director history 0.6735; + actor history 0.6740; all features 0.6740. | Director history added a small ranking improvement; subsequent additions changed little. Keep all groups as selection candidates. |

### H2. Random forest

Source: [saved notebook at commit 8bbb72e](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject/blob/8bbb72e/Modeling_scripts/success_models/random_forest.ipynb).

| Experiment | Comparison and recorded validation evidence | Historical decision and reason |
|---|---|---|
| Predictor exclusions | Match the logistic notebook's 33-predictor starting list, including removal of redundant partner features. | Keep the initial model comparison consistent; separately test adding predictors back. |
| Initial settings grid | Eight combinations of depth 6/12, minimum leaf size 5/10, and unweighted/balanced classes. Validation ROC AUC ranged from 0.6516 to 0.6606. The leading candidate's training ROC AUC was 0.9323. | Expand the search because the large training–validation gap suggested overfitting. |
| Stronger tree-growth limits | Expand to 96 combinations, including unrestricted depth, leaf sizes 25/50, feature sampling 0.5, and both split criteria. Best depth-specific ROC AUC: 0.6556 (6), 0.6606 (12), and 0.6585 (unrestricted). Larger leaf sizes did not improve the best validation AUC. | The expanded grid retained the same leading settings as the first grid. A larger search did not guarantee better generalization. |
| Split criterion | Best ROC AUC: Gini 0.6606; entropy 0.6591. | Retain Gini. The small recorded difference did not provide a compelling reason to change the default. |
| Always-Hit reference | Validation Hit F1 approximately 0.547. | Report the precision tradeoff rather than claiming the constrained model beats this baseline on Hit F1. |
| Feature groups and thresholds | Four groups × two settings × 13 thresholds = 104 candidates; 18 qualified at 70% precision. Movie characteristics with initial settings and threshold 0.50 gave approximately 70.9% precision, 15.0% recall, and F1 0.243. | Select this candidate under the precision rule. It led narrowly over history-based groups and had substantial fold variation. |
| Higher Hit threshold | Raising threshold to 0.55 for the same group/settings increased precision to about 77.3%, but reduced recall to 6.4% and F1 to 0.115. | Retain 0.50 to preserve more hit coverage. |
| Thirty-three versus 38 predictors | Adding genre count and correlated partner fields changed ROC AUC from 0.6561 to 0.6604. At threshold 0.50, precision changed from 69.62% to 68.74%, recall from 12.72% to 15.31%, and F1 from 0.2083 to 0.2423. AUC fold standard deviations were about 0.0475–0.0477. | Retain the shared 33-predictor list. The AUC gain was small relative to fold variation, and neither version met 70% precision at this cutoff. The final selected movie-characteristics group excluded these added fields anyway. |
| Number of folds | The three-versus-five-fold comparison was performed in the logistic notebook; it was not repeated here. | Use the same three folds across success models for consistency. |
| Cumulative history groups | Original-setting ROC AUC: movie characteristics 0.6535; + director history 0.6558; + actor history 0.6593; all features 0.6561. Fold standard deviations were about 0.0437–0.0477. | Differences were small relative to fold variation. Keep the feature groups as selection candidates. |

### How these records relate to the final project

The current three-class sections above record three-class searches and the current shared precision rule. Some settings, data definitions, predictors, and selected groups changed when Moderate success was introduced. A historical favorable comparison is not proof that it holds under the final outcome.

Git preserves the complete older notebooks, including plots and explanations. To inspect an old version without overwriting a current notebook, use `git show b616ff0:Modeling_scripts/success_models/logistic_regression.ipynb` or `git show 8bbb72e:Modeling_scripts/success_models/random_forest.ipynb`. Do not run the older code against the current three-class data without adapting and documenting the outcome assumptions.
