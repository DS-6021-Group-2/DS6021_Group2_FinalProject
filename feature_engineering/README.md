# Feature engineering

This folder turns saved movie data into predictors for the rating and success models.

## Run this notebook

Open [feature_engineering.ipynb](feature_engineering.ipynb), select the project Python environment, and run all cells from this folder.

| Output | Movies | Used for |
|---|---:|---|
| `../data/model_data_success.csv` | 6,919 | Predicting Bust, Moderate success, or Hit. |
| `../data/model_data_rating.csv` | 13,276 | Predicting viewer rating without financial filters. |

The notebook reads `cleaned_movies.csv`, `combined_dataset.csv`, `imdb_movies.csv`, and `lead_actor_backfill.csv` from `../data/`. The actor supplement is already saved, and no API pull is needed.

## What happens where?

1. **Steps 1–12:** inspect the financially eligible data and build features.
2. **Step 13:** verify or save the success-model table.
3. **Step 14:** prepare the broader rating cohort from the combined data and build the same features.
4. Train models in the appropriate [model folder](../modeling/README.md).

The notebook never edits the source or cleaned CSVs. If an output file already exists and matches, it is left alone. If it differs, the notebook stops. Check what changed, move the old file, and rerun.

## What the predictors describe

| Group | What the model learns about |
|---|---|
| Movie characteristics | Runtime, release year and month, genres, language, certification, and director count. |
| Director experience | Number of earlier IMDb films and years since the earliest observed film. |
| Director financial record | Hit fraction of earlier films with known finances, plus supporting count and a flag for directors with no record. |
| Director rating record | Average rating of observed earlier movies, plus supporting count and no-history flag. |
| Lead actor | Observed film activity in the previous five years, including eligible 1985–1990 IMDb credits. |
| Company and franchise | Recent production-company activity, earlier franchise films, and sequel status. |

**Smoothing** pulls small director records toward the earlier overall average, using a five-film prior. **`log1p`** compresses large experience counts while keeping zero at zero. Raw counts and averages remain available in the notebook. See the [codebook](../docs/CODEBOOK.md) for exact formulas.

Budget is included in the models as `log_budget = log10(budget)`, and the notebook keeps budget plots to help interpret it. Raw budget and revenue aren't predictors, and neither are the movie's own rating or success label. The rating file has 5,439 movies with no reported budget. Their `log_budget` is left blank, and each model imputes it with the median from its training data. The success file has no missing budgets. All missing values, category encoding, and scaling are handled inside the models using training data only.


## History coverage

Only strictly earlier years count for director/actor/company history; franchise history uses earlier dates. Co-directed films count once. Earlier ratings are TMDB snapshots linked through IMDb director IDs, not a complete set of IMDb ratings.

The lead-actor supplement was only built for movies in the success file. Rating-only movies from the early window without a verified match are flagged instead of being given a made-up history. Movies that appear in both files have the same predictors in each.

Each movie's history includes every earlier movie, including those in the test period, so test predictions work like predictions made just before each release. We did not verify whether all of this information would actually have been available at release time. For example, earlier ratings come from a recent TMDB snapshot, not the ratings as they stood back then.

To rebuild the original actor supplement, place the required IMDb downloads in `data/` and run from the repository root:

```bash
python data_processing/imdb_actor_backfill.py
```

See the [collection guide](../data_processing/README.md) for download requirements. Normal modeling uses the existing files.

`log_budget` uses positive reported budgets. The rating table keeps all movies, including **5,439 unknown budgets** stored as missing values; each training pipeline learns its own median for imputation.  Raw source CSVs are unchanged. Cleaning now labels success as 0 Bust / 1 Moderate success / 2 Hit; this notebook preserves those targets. Director financial histories still count only earlier hits, so predictors and rating data remain unchanged.
