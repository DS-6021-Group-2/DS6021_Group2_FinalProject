# Dataset guide

## Which file should I use?

| Goal | Model input | Movies | Columns | Target |
|---|---|---:|---:|---|
| Predict viewer ratings | [model_data_rating.csv](model_data_rating.csv) | **13,276** | 45 | `vote_average` |
| Predict financial success | [model_data_success.csv](model_data_success.csv) | **6,919** | 46 | `success` |


## Why are the sizes different?

**Rating data:** a movie can have a valid viewer rating even without reported finances. This table keeps eligible rated movies from the combined data without budget/revenue filters. It has **6,357 more movies** than the success table.

**Success data** only includes movies with a budget of at least $250,000 and revenue of at least $1,000, since the label depends on both. `success` is 0 = Bust (revenue/budget ≤ 1), 1 = Moderate success (between 1 and 2.5), or 2 = Hit (≥ 2.5). Movies in both files have the same predictors and ratings in each. A few runtimes are missing (8 in the rating file, 3 in the success file). Each model fills them in using only its training data. There are 2,475 busts, 1,940 moderate successes, and 2,504 hits. Movies with missing finances are left out rather than counted as busts.


## Other files

| File | Rows | What one row represents |
|---|---:|---|
| `tmdb_movies.csv` | 14,509 | One TMDB movie. |
| `imdb_movies.csv` | 764,246 | One movie–director pair. |
| `combined_dataset.csv` | 14,824 | One matched movie–director pair; **13,276 unique movies**. |
| `cleaned_movies.csv` | 6,919 | One financially eligible movie before feature engineering. |
| `imdb_lead_actor_1985_1990.csv` | 3,550 | One earlier movie–actor credit. |
| `lead_actor_backfill.csv` | 6,919 | One original movie's actor match and additional history count. |

A co-directed film has multiple rows in the director/combined tables. Model tables have **one row per movie**. See the [codebook](../docs/CODEBOOK.md) for variable definitions.

## How model files are made

[feature_engineering.ipynb](../feature_engineering/feature_engineering.ipynb) writes both files: Step 13 writes the success file and Step 14 writes the rating file. If a file already exists and matches, the notebook leaves it alone. If it differs, the notebook stops for user review.

## Coverage and missing data

The earlier-film histories only count films from earlier years, and they come from a snapshot, so some are incomplete. The extra lead-actor data was only matched for movies in the success file. The 528 rating-file movies without that data keep the TMDB counts we had and are flagged.

The data only includes movies with enough TMDB votes.

`log_budget` uses reported budgets above zero. The rating file has 5,439 movies with no known budget. These are left blank, and each model imputes them using the median budget from its training data. The success file has no missing budgets.

## Rebuilding and overwriting files

The large IMDb `.tsv.gz` downloads are only needed to rebuild the data, so they aren't in Git. You don't need them to use the existing CSVs. `.gitignore` doesn't protect CSVs that are already tracked, so rerunning the export code or pulling new changes can overwrite them.

## Old success file

`model_data_success_2026-11-04.csv` is the success file from before the switch to three categories. It labels movies as 0 (not a hit) or 1 (hit). It exists for reference, but no notebook or the app uses it, and its results should not be compared with the current three-class results.