# Model experiment logs

These tracked logs record what we compared, the validation evidence, the decision, and its limitations. They supplement the five-section model notebooks and preserve explanations that were shortened during cleanup. They address the rubric's requirement that experiments be clearly tracked and assumptions explained.

| Log | Scope |
|---|---|
| [Rating experiments](rating_experiments.md) | All eight regression methods, settings and feature comparisons, overlap removal, PCA, and director history. |
| [Success experiments](success_experiments.md) | All five final three-class classifiers, precision/recall tradeoffs, thresholds, overlap removal, PCA, and director history. |
| [Historical binary experiments](historical_binary_experiments.md) | Earlier logistic and random forest experiments, including three versus five folds, precision requirements, and predictor lists. These are not final three-class results. |

## Evaluation assumptions

- Current ratings use 13,276 movies: 9,405 for training and 3,871 for later testing. Current financial models use 6,919 movies: 5,535 for training and 1,384 for later testing.
- Training releases precede November 18, 2017; test releases are on or after that date. Three expanding chronological validation folds stay within training. Equal release dates stay together.
- Missing-value filling, encoding, scaling, polynomial expansion, PCA, and exact-redundancy removal, where used, are fitted within each training fold.
- Rating selection prioritizes mean validation MAE. Financial selection requires at least 70% mean validation hit precision, then prioritizes hit F1 among qualifying candidates. The 70% goal is different from the probability threshold used to assign a Hit label.
- Overlap review can retain fewer inputs within the documented validation tolerances. Original-to-selected changes can include settings, feature groups, thresholds, and overlap removal; they are not isolated hyperparameter effects.
- Historical outcome values and ratings are retrospective snapshots. Earlier release dates do not prove when those outcomes became available. Missing finances and the collection's eligibility rules limit generalization.
- Test results were examined repeatedly during project development. Treat them as exploratory performance estimates; use training-period validation for model decisions.

## Sources and reproduction

Current values were checked against [packaged comparisons](../../app/artifacts/comparisons.json), [shared selection policy](../../modeling/helpers/project_policy.py), model notebook outputs, and the tracked [director-history results](../../data_visualization/director_history_results.json). The logs document recorded runs; writing these logs did not retrain models.

The executable searches remain in the [rating notebooks](../../modeling/rating_models/README.md), [success notebooks](../../modeling/success_models/README.md), and [shared workflow](../../modeling/helpers/model_workflow.py). Run notebooks from their own folders using the environment described in the [project setup](../../README.md). This workspace uses `/opt/miniconda3/envs/ds6001/bin/python` for Python commands.

After a run, the `run` dictionary retains `search.cv_results_`, `selection_fold_results`, `improvement_summary`, and overlap-review candidates. In the linear notebook, each variant also has its own entry in `linear_runs`. These contain more detail than the default displayed tables.

`SHOW_EXTRA_COMPARISONS = True` displays extra comparisons, but some tables show only the first 12 rows. The full in-memory tables remain available. `SHOW_DIAGNOSTIC_DETAILS = True` displays the full diagnostic tables. Changing code cells changes notebook fingerprints; refreshing or exporting artifacts is a separate step.

Full per-movie reports in `data_visualization/results/` are local, Git-ignored outputs. They preserve original, settings-only, before-overlap-trim, and selected versions, feature-fold results, and overlap-fold results. They do not preserve every grid-search candidate's complete CV table. The tracked app comparisons preserve compact scores and metadata; these Markdown logs preserve the reasoning. Git history retains the older custom experiments.

Model-wide charts are in [model visualizations](../../data_visualization/model_visualizations.ipynb). The paired history experiment is in [history feature comparison](../../data_visualization/history_feature_comparison.ipynb).

## Updating a log

For each new experiment, record the task and outcome definition, notebook or commit, comparison, validation setup, scores, decision and reason, and any changed assumptions. Identify validation and test scores explicitly. Report small differences and precision-goal failures honestly; do not describe a test-score improvement as the basis for selection.
