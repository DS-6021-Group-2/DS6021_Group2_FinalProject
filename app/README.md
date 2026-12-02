# Movie Potential app

Live predictions from linear regression with L1 regularization (Lasso) for ratings and logistic regression with L2 regularization (Ridge) for financial categories, plus all-model comparisons and project context. Run from the repository root:

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

## How it works

Tabs open in presentation order: **About the Project → Model Comparisons → Movie Predictions**.

Select a later-test movie and click **Predict**. The app loads saved fitted pipelines, uses only their predictor columns, and shows all three financial probabilities and applies the hit threshold saved in the manifest. Toggle actual results to compare. Movies outside the financial cohort receive a rating prediction but financial prediction/outcome is unavailable. They are not labeled as busts. Training movies are excluded from the demo.

**Beat the model.** After choosing a movie, users can enter their own viewer rating (0 to 10) and, for finance-eligible movies, their own Bust, Moderate success or Hit outcome before clicking **Predict**. Both guesses are optional, and the app works the same when either or both are left blank. Clicking **Predict** locks the guesses and shows them under the release date as "Your prediction", so later edits do not change them until **Predict** is clicked again. When **Show actual results** is on, the app reports who was closer to the actual TMDB rating, using the ratings to two decimals as they appear on screen, and whether the user, the model, both or neither picked the actual financial outcome.

When Hit has the largest probability but stays below the 65% threshold, which happens for 537 of the 1,384 finance-eligible test movies, a caption explains that the label goes to the larger of the Bust and Moderate success probabilities. Movies outside the financial cohort show a dash for the hit probability along with the reason, a budget or revenue that is not reported or is below the project minimum of $250,000 budget and $1,000 revenue.

Labels in the sidebar, prediction cards, model comparisons and About tab show both the model family and regularization penalty. They are read from the validated fitted estimators so a future model update changes the labels too. Lasso names the L1 penalty, and Ridge names the L2 penalty. The financial model remains logistic regression, with its selected 65% hit-probability threshold.

Both prediction cards keep their main captions to the model name. Expand **Model details** for the rating transformation and alpha (currently quadratic (degree 2) terms and 0.003). Financial details show only the 65% hit-probability threshold and the Bust/Moderate decision rule below that threshold.

The linear notebook compares OLS, Ridge, Lasso and Elastic Net on the same training-validation folds and chooses the lowest mean validation MAE. Model Comparison shows the winner, with all four variants available in an expander. Currently Lasso uses the validation-selected representation, penalty and trimmed feature list recorded in the manifest. Logistic estimates Bust / Moderate success / Hit using overlap-reviewed, validation-selected features and settings. Below the selected hit threshold, the larger Bust/Moderate probability determines the label. Preprocessing is saved inside each fitted pipeline. No training or model search happens when the app opens. Probabilities are model estimates, not calibrated guarantees.

## Models and comparisons

`artifacts/` contains two compact fitted pipelines, a provenance manifest, and metrics for all 10 model notebooks, including the four variants within the linear family. The loader checks artifact hashes, dataset/code/shared-helper hashes, and scikit-learn version before loading models. Do not load uploaded/untrusted joblib files.

Comparison tables use larger, wrapping model names. The served model is marked **Used for predictions**, and the baseline appears last in gray. Rating tables show MAE, RMSE and R². Financial tables focus on macro F1, hit precision/recall/F1 and moderate recall, with percentage units where appropriate. Expand **Validation settings and additional test metrics** for hit thresholds, mean validation precision, accuracy and AUC metrics; the chart selector still includes all metrics. **Full results table · sort or download** preserves the interactive table and its original numeric values.

Every financial model met the 70% selection goal on validation (0.700 to 0.719), while test hit precision ranges from 0.559 to 0.647. A caption under the financial baseline explains that it predicts Hit for every movie because Hit was the most common training class (2,029 of 5,535 movies), which is why its Hit recall (1.000) and Hit F1 (0.511) are higher than those of every tuned model.

The About tab states which predictors each served model uses. The rating model uses earlier director history and five-year lead actor activity, and the financial model uses a smaller validation-selected set that does not include director, actor or company history.

Comparisons prefer current local `data_visualization/results/` reports and fall back to packaged metrics when those ignored files are absent on a fresh clone. Both sources require matching dataset/code/writer/shared-helper hashes and the three-class outcome schema. Stale results are marked unavailable. Charts keep evaluation cohorts separate. CSVs and source notebooks are read-only inputs.

## Rebuild artifacts offline

Only needed after changing model code, selection, or datasets. First ensure all model owners have current notebook reports, then run from the repository root with full project dependencies installed:

```bash
python app/export_models.py
```

This reruns the consolidated linear notebook (all four variants) and the logistic notebook's tagged training/selection cells in memory, fits only earlier training rows, and refuses to export unless every held-out prediction matches the notebook's saved report. It also packages comparison metrics. Use `--rating-only` to export the selected linear variant while retaining the verified success pipeline without fitting it again. It does not rewrite notebooks or CSVs. Commit updated artifacts together with their matching source code/data.

After adding a comparison model, use `app/export_models.py --comparisons-only` with the same Python command to refresh metrics without retraining or changing either prediction pipeline. This requires current local reports for every model.

## Deploy to Streamlit Community Cloud

Use the connected account and these settings after the changes are on GitHub:

- Repository: `DS-6021-Group-2/DS6021_Group2_FinalProject`
- Branch: **main**.
- Main file: **app/app.py**
- Python: **3.14**, matching the exported models. Confirm the platform offers it.
- Dependencies: `app/requirements.txt` (matching pinned model-library versions).
- No secrets or `.env` values are required by the app.

App URL: [ds6021group2finalproject.streamlit.app](https://ds6021group2finalproject.streamlit.app/).

The folder reorganization keeps `app/app.py`, `app/requirements.txt`, and the deployment branch unchanged. No Community Cloud entry-point or dependency-path change is needed. After the approved changes are pushed, reboot the app to clear cached helper modules from the previous directory layout.

Do not retrain models on startup. If Python 3.14 or the pinned dependencies are unavailable on the platform, stop and choose a compatible hosting environment rather than silently loading models under different library versions. After changing import paths, [reboot the Cloud app](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/reboot-your-app) to clear modules retained by the previous process.

## Files and verification

- `app.py`: UI and cached prediction calls.
- `__init__.py`: identifies the app package so imports use `app.model_utils` instead of an older cached `model_utils` module.
- `model_utils.py`: read-only data, validated models, and predictions.
- `export_models.py`: explicit offline build, never imported by the app.
- `verify_models.py`: read-only inventory, score, pipeline, and Streamlit UI checks.
- `artifacts/`: portable models and verified comparison scores.

AI-assisted implementation. Tests compared all **3,871 lasso predictions** and **1,384 three-class logistic probability vectors/labels** with the notebooks after serialization/reload. Streamlit AppTest verified live Predict, selection reset, actual outcomes, missing financial data, training exclusion, and portable comparison loading without local reports. Dataset SHA-256 hashes stayed unchanged. Browser-based visual verification could not complete because browser access was unavailable.

## Verify consistency

From the repository root:

```bash
python app/verify_models.py
```

Checks every current notebook against app inventory and packaged metrics, then verifies the loaded Lasso/logistic estimator types, notebook provenance, selected features/thresholds, held-out predictions, and live UI behavior. Full per-movie comparisons use existing local reports when available, and the lasso metrics are also checked directly against the manifest. The financial pipeline has been rebuilt for all three categories, and old binary artifacts and scores are rejected. UI model names and rating hyperparameter captions are read from the exported manifest to avoid stale labels.


Financial boundaries: **Bust ≤1×**, **Moderate success >1× and <2.5×**, **Hit ≥2.5×** budget. Missing financial outcomes remain unavailable. Model comparisons include macro F1 and moderate recall in addition to hit metrics, and binary-era results are not mixed with current reports.

Model Comparison includes **Before overlap trim** to preserve the previous selected model. The new selected predictors/settings come from chronological training-validation comparisons, not test performance. The diagnostics guide records removed features and VIF changes, and datasets retain their complete feature columns.


The exporter stops at the notebook cell tagged `model-training` and reads its `run` result. It does not depend on cell numbers or execute the results/diagnostics/report sections. Keep that tag on the training cell when reorganizing notebooks. Shared workflow code is included in report/artifact provenance checks.

The shared policy defines the common financial precision/F1 goal and is checked with every model report. Main-branch binary snapshot data is not loaded by the app.
