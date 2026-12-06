# Historical financial experiments: earlier two-class outcome

These are development experiments from before Moderate success became a separate outcome. The earlier labels were **1 = Hit** (revenue/budget ≥ 2.5) and **0 = Non-hit**, then called Bust (ratio < 2.5). The old zero class therefore included movies that are Moderate success in the final project. Do not present these values as final three-class results.

The records below are recovered from saved notebook outputs and written experiment logs, not newly rerun results. They preserve model-specific comparisons and explanations removed from the condensed notebooks. They are historical evidence, not justification for claiming that every experiment was rerun after the outcome changed.

## H1. Logistic regression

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

## H2. Random forest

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

## How these records relate to the final project

The [current success log](success_experiments.md) records three-class searches and the current shared precision rule. Some settings, data definitions, predictors, and selected groups changed when Moderate success was introduced. A historical favorable comparison is not proof that it holds under the final outcome.

Git preserves the complete older notebooks, including plots and explanations. To inspect an old version without overwriting a current notebook, use `git show b616ff0:Modeling_scripts/success_models/logistic_regression.ipynb` or `git show 8bbb72e:Modeling_scripts/success_models/random_forest.ipynb`. Do not run the older code against the current three-class data without adapting and documenting the outcome assumptions.
