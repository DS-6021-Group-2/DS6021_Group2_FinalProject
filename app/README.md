# Movie Success Prediction app

**UVA DS 6021 · Group 8**

[Open the app](https://ds6021group2finalproject.streamlit.app/) to explore the project, compare models, and predict movie outcomes.

## Run locally

Use Python **3.14** and run these commands from the repository root:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

The app reads saved datasets and fitted models. It needs no API credentials and does not train models or modify CSVs when opened.

## Using the app

1. **About the Project:** research question, data sources, methods, and limitations.
2. **Model Comparisons:** results for five rating and five financial model setups. Expand the linear-model section to compare OLS, Ridge, Lasso, and Elastic Net.
3. **Movie Predictions:** select a movie, optionally enter your own guesses, and click **Predict**. Turn on **Show actual results** to compare outcomes and see how your guesses performed.

The demo uses later-test movies released on or after November 18, 2017. Movies outside the financial cohort show a rating prediction, with financial results marked unavailable. They are not assigned a Bust label.

## Prediction models

| Task | Saved model | Selected settings |
|---|---|---|
| Viewer rating, 0–10 | Linear regression with L1 regularization (Lasso) | Quadratic terms; alpha 0.003 |
| Financial category | Logistic regression with L2 regularization (Ridge) | C = 1; Hit probability threshold 65% |

Actual financial labels use revenue divided by budget: **Bust ≤1×**, **Moderate success >1× and <2.5×**, **Hit ≥2.5×**. For predictions, a Hit requires at least 65% probability; below that threshold, the larger Bust or Moderate probability determines the label. Probabilities are model estimates.

Predictors and settings were selected using chronological training-validation folds. The 70% validation hit-precision goal is separate from the 65% prediction threshold. See the [experiment logs](../docs/experiments/README.md) for comparisons and decision explanations.

## Verify consistency

From the repository root:

```bash
python app/verify_models.py
```

This checks model loading, recorded scores and predictions, all three financial labels, UI behavior, and unchanged datasets. It also checks that comparisons work without local report files.

The loader validates model, dataset, notebook, helper, and package-version fingerprints. Stale comparisons are marked unavailable; invalid prediction artifacts prevent model loading.

## Rebuild artifacts offline

Only needed after model or data changes. Refresh the affected notebooks' saved reports first, then run:

```bash
python -m pip install -r requirements.txt
python app/export_models.py
```

The exporter retrains the linear variants and logistic model using training data and checks predictions against saved reports before exporting. It does not rewrite notebooks or CSVs. Keep the training cell's `model-training` tag when reorganizing a notebook.

- `python app/export_models.py --rating-only`: rebuild the rating pipeline and retain the verified financial pipeline.
- `python app/export_models.py --comparisons-only`: refresh comparison metrics without retraining; requires current local reports for every model.

Commit matching source and artifacts together. Technical details are in [artifacts/README.md](artifacts/README.md).

## Deploy to Streamlit Community Cloud

| Setting | Value |
|---|---|
| Repository | `DS-6021-Group-2/DS6021_Group2_FinalProject` |
| Branch | `main` |
| Main file | `app/app.py` |
| Python | 3.14 |
| Dependencies | `app/requirements.txt` |

Push updates to `main` to update the connected deployment. No secrets are needed. Keep the pinned package versions; reboot the Cloud app after import-path changes to clear old cached modules.

## Files

| File | Purpose |
|---|---|
| `app.py` | Interface and prediction calls. |
| `model_utils.py` | Dataset access, validation, and predictions. |
| `export_models.py` | Offline model and comparison export. |
| `verify_models.py` | Saved-model and interface checks. |
| `artifacts/` | Fitted pipelines, fingerprints, and comparison metrics. |
