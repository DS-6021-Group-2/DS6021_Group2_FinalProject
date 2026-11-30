# DS 6021 Movie Prediction Project

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ds6021group2finalproject.streamlit.app/)

#### Shuvam Chowdhury, Merasia Johnson, Claire Jones, Daniel Nachmann, Walt Roou

We predict two things from movie characteristics and earlier film history:

- **Viewer rating:** the movie's TMDB `vote_average`.
- **Financial success:** **bust** (revenue/budget ≤1), **moderate success** (1<ratio<2.5), or **hit** (ratio ≥2.5).

## Start here

The datasets are already saved. Start with linear or logistic regression; collection notebooks are only needed when rebuilding the data.

| I want to… | Open |
|---|---|
| Run the prediction app | [App guide](app/README.md) |
| Predict viewer ratings | [Linear rating model](modeling/rating_models/linear_model.ipynb) |
| Predict financial categories | [Logistic success model](modeling/success_models/logistic_regression.ipynb) |
| Compare the other models | [Modeling guide](modeling/README.md) |
| Understand the datasets or variables | [Dataset guide](data/README.md) · [Codebook](docs/CODEBOOK.md) |

Use the [project environment](#environment-and-running-the-project) and run notebooks from their own folders, from top to bottom. No particular kernel name is required.

## How the project fits together

**Collect → combine → clean → create features → train and compare models**

| Folder | Purpose |
|---|---|
| [Collection and cleaning](data_processing/README.md) | Get the source data, join movies to directors, and prepare financial labels. |
| [Feature engineering](feature_engineering/README.md) | Build the two model datasets. |
| [App](app/README.md) | Saved L1-regularized linear (Lasso) and L2-regularized logistic predictions, model comparisons, and project context. |
| [Modeling](modeling/README.md) | Separate rating regressors and three-class financial classifiers. |
| [Visualizations](data_visualization/README.md) | Compare all model results and inspect prediction errors. |
| [Data](data/README.md) | Saved source files and model inputs. |
| [Tests](tests/README.md) | Optional model and data verification checks. |
| [Documentation](docs/README.md) | Codebook, project log, and AI usage documentation. |
| [Deliverables](deliverables/README.md) | Final presentation and executive summary (pending). |

Feature engineering produces **`model_data_rating.csv`** (13,276 movies) and **`model_data_success.csv`** (6,919 movies). Each model folder uses its matching dataset.

## Key Findings

These are saved **later-test** results, not validation scores. Each task has its own cohort; compare models within a task.

| Task | Model served by the app | Later-test results |
|---|---|---|
| Viewer ratings; 3,871 movies | Linear regression with L1 regularization (Lasso); alpha 0.003, quadratic numeric features | MAE **0.496**, RMSE **0.633**, R² **0.283** |
| Financial categories; 1,384 movies | Logistic regression with L2 regularization (Ridge); C = 1, hit-probability threshold 65% | Macro F1 **0.426**, hit precision **64.7%**, hit recall **20.4%**, hit F1 **0.310** |

Lasso reduces rating MAE by about **19%** versus the training-mean baseline (0.612). The financial model improves hit precision and macro F1 over the always-Hit baseline (34.3% and 0.170), but its hit F1 is below that baseline's 0.511. All financial models met the 70% mean validation precision goal; none reached 70% on the later test movies.

Predictors and settings are selected using three expanding chronological validation folds before **2017-11-18**; later movies form the test set. Missing finances, incomplete retrospective histories, and repeated test inspection limit generalization.

## Environment and running the project

Verified with **Python 3.14.8**. Use Python 3.14 and the pinned [project dependencies](requirements.txt) for the supplied model artifacts. From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

On Windows, activate with `.venv\Scripts\activate`. An existing compatible environment also works. The app reads saved datasets and fitted models; it needs no API credentials and never retrains on startup.

For notebooks, select this environment's Python interpreter in your notebook editor. For JupyterLab, optionally install and launch it with `python -m pip install jupyterlab` and `python -m jupyterlab`. Run notebooks from their own folders. Collection notebooks are optional rebuild steps and can overwrite outputs or request external data.

Run the existing checks from the repository root:

```bash
python tests/verify_diagnostics.py
python tests/verify_financial_outcomes.py
python tests/verify_model_workflow.py
python tests/verify_overlap_review.py
python tests/verify_project_consistency.py --artifacts
python app/verify_models.py
```

## Documentation and Deliverables

| Document | Status |
|---|---|
| [Codebook](docs/CODEBOOK.md) | Dataset variables, targets, and interpretation. |
| [Project log](docs/PROJECT_LOG.md) | Weekly updates, presentation roles, and final submission tasks. |
| [AI usage](docs/AI_USAGE.md) | Placeholder; actual usage and verification must be documented by the team. |
| [Executive summary](deliverables/EXECUTIVE_SUMMARY.md) | Revised summary of methods, verified findings, and limitations; ready for team review. |
| [Presentation](deliverables/README.md#presentation) | Pending; add the final deck here. |

## Sources

[TMDB](https://developer.themoviedb.org/) supplies movie details, ratings, and finances. [IMDb](https://datasets.imdbws.com/) supplies film and person identities for earlier-film histories. The source snapshots are documented as collected on October 28, 2026; later downloads can differ.

Collection credentials belong in the ignored root `.env` file; setup details are in the [data processing guide](data_processing/README.md).

Rating linear methods (OLS, Ridge, Lasso and Elastic Net) are compared in one [linear-model notebook](modeling/rating_models/linear_model.ipynb). The app serves its validation-selected winner, currently Lasso, and retains every variant in Model Comparison.
