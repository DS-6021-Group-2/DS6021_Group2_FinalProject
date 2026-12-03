# Saved app artifacts

Fitted models and metadata the app loads at startup. [`../export_models.py`](../export_models.py) builds them from the Lasso model in the [linear notebook](../../modeling/rating_models/linear_model.ipynb) and the model in the [logistic notebook](../../modeling/success_models/logistic_regression.ipynb). Both models are trained only on movies released before the test cutoff. Before saving anything, the export script checks that the test predictions match the ones in the notebooks' saved reports.

- `rating_pipeline.joblib`: the rating model (preprocessing, quadratic features, and lasso regression).
- `success_pipeline.joblib`: the financial success model (preprocessing and three-class logistic regression with classes 0 = Bust, 1 = Moderate success, and 2 = Hit).
- `manifest.json`: everything required to ensure the app uses the models correctly. Contains expected inputs, selected parameters, hit threshold, class labels, and package versions. Also contains dataset, code, and shared-helper provenance hashes in order to determine if models are out of date.
- `comparisons.json`: compact verified metrics for all 10 model notebooks. This includes all four linear variants in one family report with no duplicate prediction arrays.

Only load `.joblib` files from this repo. 

Rebuild them whenever their source notebooks or model datasets change; never retrain during app startup. See the parent README for rebuild instructions.