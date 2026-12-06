# Experiment logs

These logs explain what we tried in Movie Success Prediction, the validation results, and why we kept or rejected each setup. They preserve explanations that were shortened in the model notebooks.

| Log | What it covers |
|---|---|
| [Viewer ratings](rating_experiments.md) | Sources for all five rating setups, including the four linear variants, feature comparisons, PCA, and director history. |
| [Financial success](success_experiments.md) | Sources for all five financial classifiers and their experiments. Earlier binary experiments are preserved in a separate section of this same log. |

## Sources for each model

Open [rating sources](rating_experiments.md#source-notebooks-by-model) or [success sources](success_experiments.md#source-notebooks-by-model) to find each model's current notebook and earlier experiment version. The current notebook links lead to the final workflow; Git commit links preserve the original, longer comparisons and explanations. Each additional experiment also identifies its notebook, shared helper, or saved results.

There are two experiment logs. The [earlier binary experiments](success_experiments.md#earlier-binary-experiments) now sit at the end of the success log and are clearly distinguished from the final three-class results.

## How models were compared

Training uses movies released before November 18, 2017. The test period starts on that date.

| Task | Training movies | Test movies |
|---|---:|---:|
| Viewer rating | 9,405 | 3,871 |
| Financial success | 5,535 | 1,384 |

We compared predictors, model settings, and financial prediction thresholds using three expanding chronological validation folds within the training data. Preprocessing was fitted separately within each training fold. After selection, the chosen models were fitted on all training movies and evaluated on the separate later test movies.

- **Ratings:** prioritize the lowest average validation MAE.
- **Financial success:** require at least 70% average validation hit precision, then prioritize hit F1 among qualifying candidates. The precision goal is different from the probability threshold used to label a movie as a Hit.

We also tested removing overlapping predictors, allowing small changes in validation scores in exchange for fewer inputs. Each log explains the rules. Original-to-selected comparisons can include several changes, so they do not isolate the effect of one setting.

## Where to find the evidence

The logs use saved notebook outputs, [packaged comparison results](../../app/artifacts/comparisons.json), and [director-history results](../../data_visualization/director_history_results.json). Earlier notebooks are linked by Git commit in each model's source table. Writing these logs did not retrain models.

Full local reports are saved in `data_visualization/results/` and ignored by Git. They include original, settings-only, before-trim, and selected results, predictions, and fold records. They do not contain every grid-search candidate's scores.

See [model visualizations](../../data_visualization/model_visualizations.ipynb) for comparison graphs and [history feature comparison](../../data_visualization/history_feature_comparison.ipynb) for the director-history experiment. Data coverage and history limitations are described in the [codebook](../CODEBOOK.md#interpretation).

## Viewing more detail

Follow the [modeling guide](../../modeling/README.md) to run a notebook from its own folder. Set `SHOW_EXTRA_COMPARISONS = True` for extra comparisons or `SHOW_DIAGNOSTIC_DETAILS = True` for full diagnostics. Some displayed tables show only the first 12 rows.

After a run, full search and comparison tables are available in `run['search'].cv_results_`, `run['selection_fold_results']`, `run['improvement_summary']`, and `run['overlap_review']`. The linear notebook also keeps each variant in `linear_runs`. If notebook code changes, follow the [artifact refresh instructions](../../app/README.md#rebuild-artifacts-offline) before updating the app.

For a new experiment, add what you compared, its validation scores, your decision and reason, and a link to the supporting notebook or report. Label any test scores separately.
