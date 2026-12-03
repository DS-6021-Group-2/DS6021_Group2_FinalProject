# DS 6021 Movie Prediction Project

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ds6021group2finalproject.streamlit.app/)

#### Shuvam Chowdhury, Merasia Johnson, Claire Jones, Daniel Nachmann, Walt Roou

We predict two things from movie characteristics and earlier film history:

- **Viewer rating:** the movie's TMDB `vote_average`.
- **Financial success:** **bust** (revenue/budget ≤1), **moderate success** (1<ratio<2.5), or **hit** (ratio ≥2.5).


## Start here

The datasets are already in the repo, so no extra data collection is necessary. The simplest way to see the results is the Streamlit link above. More information about the dashboard can be found here: [App guide](app/README.md).

To compare models, start with these two notebooks:

[Linear rating model](modeling/rating_models/linear_model.ipynb) compares OLS, Ridge, Lasso, and Elastic Net regressions for predicting ratings

[Logistic success model](modeling/success_models/logistic_regression.ipynb) predicts financial success based on the classes mentioned above

The [Modeling guide](modeling/README.md) compares the other models we tried, and the [Dataset guide](data/README.md) and [Codebook](docs/CODEBOOK.md) explain the variables we used. 


## How the project is organized

The pipeline used is as follows:

**Collect → combine → clean → create features → train and compare models**


- [Collection and cleaning](data_processing/README.md) gets the source data, joins movies to directors, and prepares financial labels.
- [Feature engineering](feature_engineering/README.md) builds the two model datasets, `model_data_rating.csv` (13,276 movies) and `model_data_success.csv` (6,919 movies).
- [App](app/README.md) saves L1-regularized linear (Lasso) and L2-regularized logistic predictions, model comparisons, and project context. Also has information regarding the Streamlit app.
- [Modeling](modeling/README.md) contains rating regressors and three-class financial classifiers.
- [Visualizations](data_visualization/README.md) compares all model results and examines prediction errors.
- [Data](data/README.md) holds source files and model inputs.
- [Tests](tests/README.md) contains optional model and data verification checks.
- [Documentation](docs/README.md) contains the codebook, project log, executive summary, and AI usage documentation.


## Results

We tuned predictors and settings using three expanding, time-ordered validation folds on movies released before November 18, 2017. Movies released after that date are the test set, and all numbers below come from it. The two tasks use different sets of movies, so compare models within a task, not across tasks.

**Ratings (3,871 test movies).** Our best model was Lasso (alpha = 0.003, with quadratic terms for the numeric features). Its MAE was **0.496**, about 19% lower than simply predicting the training average (0.612). RMSE was 0.633 and R² was 0.283. The app uses Lasso because it won in validation, and its Model Comparison page still shows the other linear models.

**Financial success (1,384 test movies).** We used L2-regularized logistic regression (C = 1) and only call a movie a hit when the predicted hit probability is at least 65%. Macro F1 was **0.426**, compared with 0.170 for always guessing "hit." The model is fairly reliable when it does predict a hit: its precision is 64.7%, against 34.3% for the baseline. But its recall is only 20.4%, so its hit F1 (0.310) is lower than the always-hit baseline's (0.511). Our goal was 70% hit precision. Every financial model reached that on average in validation, but none did on the test set.

**Limitations.** Many movies are missing budget or revenue data, and some of the earlier-film histories are incomplete. We also looked at the test results more than once during the project. All of this means generalizability is limited.


## Environment and running the project

Verified with **Python 3.14.8**. Use Python 3.14 and the pinned [project dependencies](requirements.txt) for the supplied model artifacts. From the repo root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate  # Windows: `.venv\Scripts\activate`
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

An existing compatible environment also works. The app only reads saved datasets and fitted models, so it does not need API credentials.

For notebooks, select this environment's Python interpreter in your notebook editor. For JupyterLab, install and launch it with `python -m pip install jupyterlab` and `python -m jupyterlab`. Collection notebooks are only needed to rebuild the data. They call external APIs and can overwrite the saved files.

To run the checks from the repo root:

```bash
python tests/verify_diagnostics.py
python tests/verify_financial_outcomes.py
python tests/verify_model_workflow.py
python tests/verify_overlap_review.py
python tests/verify_project_consistency.py --artifacts
python app/verify_models.py
```

## Documentation

- [Codebook](docs/CODEBOOK.md) details variables, targets, and interpretation. 
- [Project log](docs/PROJECT_LOG.md) shows weekly updates, presentation roles, and final submission tasks. 
- [Executive summary](docs/EXECUTIVE_SUMMARY.md) summarizes the methods, verified findings, and limitations.
- [AI usage](docs/AI_USAGE.md) explains how the team used AI throughout the project.  
- Presentation is pending. The final deck will be added to the docs folder. 

## Sources

[TMDB](https://developer.themoviedb.org/) supplies movie details, ratings, and finances. [IMDb](https://datasets.imdbws.com/) supplies film and person identities for earlier-film histories. The source snapshots are documented as collected on October 28, 2026; later downloads can differ.

Collection credentials belong in the gitignored root `.env` file; setup details are in the [data processing guide](data_processing/README.md).