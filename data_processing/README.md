# Collection and cleaning

This folder gets the source data, joins TMDB movies to IMDb directors, and prepares the financial labels. **Use the saved CSVs unless you intend to rebuild them.**

## Run order

Use the project Python environment, run notebooks from this folder, and follow this order:

1. [pulling_tmdb_data.ipynb](pulling_tmdb_data.ipynb) -> `tmdb_movies.csv` — 14,509 movies 
2. [pulling_imdb_data.ipynb](pulling_imdb_data.ipynb) -> `imdb_movies.csv` — 764,246 movie–director pairs 
3. [combining_data.ipynb](combining_data.ipynb) -> `combined_dataset.csv` — 14,824 matched movie–director pairs 
4. [data_cleaning.ipynb](data_cleaning.ipynb) -> `cleaned_movies.csv` — 6,919 financially eligible movies 

Collection, joining, and cleaning can overwrite their outputs. Reading the installed CSVs for analysis does not require rerunning these steps.

## What we collected

We pulled TMDB movies released from 1990 to 2025 with at least 100 votes, keeping up to 500 of the most-voted movies each year. For each one we saved ratings, finances, genres, cast, production companies, collections, and US certification.

From IMDb we took feature films with their release years and directors. A movie with two directors gets two rows. We matched the two sources on `imdb_id` instead of titles or director names because those are not unique.

The join matches 13,276 movies. The combined file has 14,824 rows because co-directed movies appear once per director. Movies that didn't match were dropped.


## Financial cleaning

| Step | What it does |
|---|---|
| One row per movie | Combines co-directors into a single row. |
| Financial floors | Keeps budgets of at least $250,000 and revenues of at least $1,000. This also drops some valid low-budget films. |
| Target | `success`: 0 = Bust (ratio ≤ 1); 1 = Moderate success (1 < ratio < 2.5); 2 = Hit (ratio ≥ 2.5). |
| Runtime | Changes runtimes with zero to missing for later training-only imputation. |
| Certification | Fills missing values with `Unknown`; groups R and NC-17 together. |

The result has 2,475 busts, 1,940 moderate successes, and 2,504 hits out of 6,919 movies. Zero financial values are treated as unreported, not busts. The separate rating dataset is later built from the broader combined data without these financial filters; see [feature engineering](../feature_engineering/README.md) for further information.

## Setup for rebuilding

Source snapshots were collected on October 28, 2026; later pulls can change.

- TMDB: put the Read Access Token in the repo-root `.env` as `token=<your token>`. Git ignores the `.env` file. See the [TMDB API documentation](https://developer.themoviedb.org/) to get a Read Access Token.
- IMDb director data: place `title.basics.tsv.gz`, `title.crew.tsv.gz`, and `name.basics.tsv.gz` from [IMDb's dataset page](https://datasets.imdbws.com/) in `data/`. The actor supplement also needs `title.principals.tsv.gz`. IMDb datasets are for personal, non-commercial use only.

## Other files

| File | Purpose |
|---|---|
| [api_access.ipynb](api_access.ipynb) | Preview the saved TMDB CSV without an API request. |
| [tmdb.py](tmdb.py) | Optional TMDB connection test. Running it makes an API request. |
| [imdb_actor_backfill.py](imdb_actor_backfill.py) | Builds the 1985–1990 lead-actor data for movies in the success file. Stops if an existing output differs. |

For the actor script, run from the repo root:

```bash
python data_processing/imdb_actor_backfill.py
```
