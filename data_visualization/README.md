# Model visualizations

Open [model_visualizations.ipynb](model_visualizations.ipynb) for graphs comparing five rating-model families and five success models. The linear family includes OLS, Ridge, Lasso and Elastic Net.

## Refresh graphs

1. Save and Run All in the model notebooks you want to compare.
2. Run this notebook from `data_visualization/` using the project Python environment.

If a report is missing or stale, rerun its model notebook first. Reports in `results/` are generated locally and ignored by Git. This notebook does not train models or change CSVs.

## Plot controls

- `SHOW_LINEAR_VARIANTS = True`: show all four variants from the one linear-family report; False shows only its validation-selected winner.
- `MODEL_VARIANT`: `"Selected"`, `"Before overlap trim"`, or `"Original"`.
- `RATING_MODELS` / `SUCCESS_MODELS`: models to display; keep at least one per task.
- `SAVE_FIGURES = True`: export PNGs to the ignored `figures/` folder.

## Reading the graphs

The notebook plots prediction errors, training vs. test scores, confusion matrices, ROC curves, and precision, recall, and F1. For ratings, lower error is better. For financial success, start with macro F1, balanced accuracy, moderate-success recall, and the 3×3 confusion matrices. The ROC and precision–recall curves treat it as hit versus moderate success and bust combined. A model can have high hit precision and still miss most hits, so inspect both.

These are test-set plots. Use them to understand the final models, not to pick settings. We chose settings with training validation.

Each report includes both the **Selected** model and the **Before overlap trim** model, which is the version from before we removed overlapping features. The model notebooks show how the two compare in validation and VIF.

## Shared feature experiment

[history_feature_comparison.ipynb](history_feature_comparison.ipynb) tests whether the nine director-history features help. It fits the Lasso rating model and the three-class logistic model twice, once with those features and once without, and tunes both versions the same way. Tuning uses nested time-based validation: within each of three outer training windows, an inner split picks the settings, and the model is then scored on that window's outer validation movies. The financial models use the same 70% hit-precision goal as everywhere else. The test set isn't used. Unlike the main notebook, this one trains models.

Current full-history experiment (mean outer validation scores):

| Metric | Without director history | With all nine fields |
|---|---:|---:|
| Lasso rating MAE ↓ | 0.5190 | 0.5182 |
| Logistic macro F1 ↑ | 0.3743 | 0.3874 |
| Logistic hit F1 ↑ | 0.2585 | 0.2834 |


Director history barely changes rating error, and the small gain wasn't consistent across folds. It helps the financial model more: macro F1 and hit F1 improved in all three folds.

One thing to note: in two of the three outer windows, neither version of the financial model reached the 70% precision goal during tuning. We kept the goal as it was. These come from validation, not the test set, and they don't show that director history causes success.


Fold-level comparison metadata is saved in [director_history_results.json](director_history_results.json) for review without rerunning the experiment; the large per-movie model reports remain ignored.
