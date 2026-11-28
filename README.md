# DS 6021 Movie Prediction Project
#### Shuvam Chowdhury, Merasia Johnson, Claire Jones, Daniel Nachmann, Walt Roou

We predict two things from movie characteristics and earlier film history:

- **Viewer rating:** the movie's TMDB `vote_average`.
- **Financial success:** **bust** (revenue/budget ≤1), **moderate success** (1<ratio<2.5), or **hit** (ratio ≥2.5).

## Start here

The datasets are already saved. Start with linear or logistic regression; collection notebooks are only needed when rebuilding the data.

| I want to… | Open |
|---|---|
| Run the prediction app | [App guide](app/README.md) |
| Predict viewer ratings | [Linear rating model](Modeling_scripts/rating_models/linear_model.ipynb) |
| Predict financial categories | [Logistic success model](Modeling_scripts/success_models/logistic_regression.ipynb) |
| Compare the other models | [Modeling guide](Modeling_scripts/README.md) |
| Understand the datasets or variables | [Dataset guide](data/README.md) · [Codebook](CODEBOOK.md) |

Use the **`ds6001` Python kernel** and run notebooks from their own folders, from top to bottom.

## How the project fits together

**Collect → combine → clean → create features → train and compare models**

| Folder | Purpose |
|---|---|
| [Collection and cleaning](collecting_and_cleaning_data_scripts/README.md) | Get the source data, join movies to directors, and prepare financial labels. |
| [Feature engineering](Feature_engineering_scripts/README.md) | Build the two model datasets. |
| [App](app/README.md) | Live lasso/logistic predictions, all-model comparisons, and project context. |
| [Modeling](Modeling_scripts/README.md) | Separate rating regressors and three-class financial classifiers. |
| [Visualizations](Data_visualization/README.md) | Compare all model results and inspect prediction errors. |
| [Data](data/README.md) | Saved source files and model inputs. |
| [Tests](tests/README.md) | Optional model and data verification checks. |

Feature engineering produces **`model_data_rating.csv`** (13,276 movies) and **`model_data_success.csv`** (6,919 movies). Each model folder uses its matching dataset.

## Sources

[TMDB](https://developer.themoviedb.org/) supplies movie details, ratings, and finances. [IMDb](https://datasets.imdbws.com/) supplies film and person identities for earlier-film histories. The source snapshots were collected on October 28, 2026; later downloads can differ.

Dependencies are listed in [requirements.txt](requirements.txt). Collection credentials belong in the ignored root `.env` file; setup details are in the collection guide.

Rating linear methods (OLS, Ridge, Lasso and Elastic Net) are compared in one [linear-model notebook](Modeling_scripts/rating_models/linear_model.ipynb). The app serves its validation-selected winner, currently Lasso, and retains every variant in Model Comparison.
