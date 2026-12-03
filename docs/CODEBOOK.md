# Movie dataset codebook

## Files and targets

| File in `data/` | Row represents | Use |
|---|---|---|
| `tmdb_movies.csv` | Movie | Characteristics, ratings and finances. |
| `imdb_movies.csv` | Movie–director pair | IMDb IDs and career history. |
| `combined_dataset.csv` | Matched movie–director pair | Joined on `imdb_id`; co-directors repeat movies. |
| `cleaned_movies.csv` | Financially eligible movie | Input to financial feature engineering. |
| `model_data_rating.csv` | Movie; 13,276 rows | Target: `vote_average`. |
| `model_data_success.csv` | Movie; 6,919 rows | Target: `success`; retains `vote_average`. |

The success file only includes movies with a budget of at least $250,000 and revenue of at least $1,000. The rating file is not filtered on finances. Both files have the same 40 predictors, plus four ID and date columns the models do not use. Some models drop predictors during feature selection, but the CSVs keep all predictors.

| `success` | Category | Revenue / budget |
|---|---|---|
| 0 | Bust | ≤ 1 |
| 1 | Moderate success | > 1 and < 2.5 |
| 2 | Hit | ≥ 2.5 |

Movies with missing finances are uncategorized. The categories are based on revenue divided by budget, not profit. Any hit rate we report counts only Hit (2), not Moderate success.

## Source and identification fields

| Variable(s) | Meaning |
|---|---|
| `tmdb_id`, `imdb_id` | Movie IDs; join on `imdb_id` (`tt…`). |
| `title` → `title_tmdb`, `title_imdb` | Titles from each source. Both are called `title` before the join, which adds the suffixes. |
| `release_date`, `startYear` | TMDB date; IMDb year. |
| `nconst` | IMDb director ID (`nm…`). |
| `imdb_director_ids`, `imdb_directors` | Aggregated director IDs/names. |
| `budget`, `revenue` | Nominal USD; zero means unreported. |
| `runtime` | Minutes; zero becomes missing. |
| `genres`, `production_companies`, `top_cast` | `\|`-separated lists; up to five cast names. |
| `director_tmdb`, `director_imdb` | Director names from each source. Both are called `director` before the join. |
| `original_language`, `us_certification` | Language code; US content rating (`Unknown` if blank; R/NC-17 grouped). |
| `collection_id`, `collection_name` | Franchise ID and name if TMDB lists one, otherwise blank. |
| `vote_average`, `vote_count`, `popularity` | TMDB rating (0–10), votes, snapshot popularity. |
| `revenue_to_budget` | Used to make the labels and for analysis. Not a predictor. |

## Engineered predictors

| Variable(s) | Definition |
|---|---|
| `log_budget` | `log10(budget)`; missing if nonpositive. |
| `release_year`, `release_month` | Release year; categorical month. |
| `n_genres`, `genre_*` | Genre count; 1 if the film is classified as genre *. |
| `imdb_director_count` | Current movie's director count. |
| `is_english`, `is_sequel` | 1 if the original language is English. 1 if an earlier film from the same series is in the data. |
| `dir_prior_films_log1p` | Log count of earlier IMDb feature films. |
| `dir_years_active_log1p` | Log years since earliest observed IMDb film. |
| `dir_prior_known_films_log1p` | Log count of earlier financially eligible films. |
| `dir_prior_success_rate_smoothed` | `(earlier hits + 5 × earlier global hit fraction)/(known films + 5)`; pulls directors with few known films toward the overall hit rate. global fallback: 0.5. |
| `dir_prior_rating_smoothed` | `(earlier rating sum + 5 × earlier global mean)/(rated films + 5)`; global fallback: 5.0. |
| `dir_prior_rated_films_log1p` | Log count of distinct earlier rated films across directors. |
| `dir_first_film`, `dir_no_track_record`, `dir_no_rating_history` | 1 if the director has no earlier films, no earlier financial outcomes, or no earlier ratings, respectively. |
| `lead_actor_films_5yr_backfilled_log1p` | Log five-year film count for first-listed TMDB actor, including IMDb supplement. |
| `company_films_5yr_log1p` | 	Log of the five-year film count for whichever production company has the most films during that time period. |
| `franchise_prior_films_log1p` | Log count of earlier collection films. |
| `backfill_unavailable` | 1 if the movie needed the actor supplement but no reliable match was found. |

`*_log1p` means `ln(1 + value)`. Actor supplement: `imdb_lead_actor_1985_1990.csv`; matching/counts: `lead_actor_backfill.csv`. Existing credits are not double-counted.


## Interpretation

- History features only count films from earlier years. Franchise counts use earlier release dates instead. A co-directed film counts once.
- The histories come from a snapshot, so some are incomplete. Earlier ratings come from TMDB. IMDb is only used to identify people and their careers, not for ratings or finances.
- Outcomes, revenue, the revenue/budget ratio, popularity, vote count, and IDs are never used as predictors. Missing values are filled in using training data only.
- Models are trained on movies released before November 18, 2017, using three expanding validation folds. Rating models are chosen by lowest MAE. Financial models must average at least 70% hit precision in validation, and the one with the highest hit F1 is chosen. We also report macro F1 and moderate-success recall. Test results can differ from validation.



More details: [data](../data/README.md), [modeling](../modeling/README.md), [diagnostics](../modeling/DIAGNOSTICS.md), [shared goals](../modeling/helpers/project_policy.py). `model_data_success_2026-11-04.csv` is an unused binary snapshot.
