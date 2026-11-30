# Reel Predictions Executive Summary

## Background

Understanding movie performance could help the film industry assess audience response and financial risk. Movie characteristics and directors' earlier work may offer useful predictive information. Our research question was: **How accurately can we predict a movie's TMDB viewer rating and classify its box-office performance as a Bust, Moderate success, or Hit using movie characteristics and its director's earlier film history?**

## Objective

We combined TMDB movie data with IMDb director histories to compare models for two outcomes: a numeric TMDB viewer rating on a **0–10 scale** and a financial category. Financial performance was defined using reported revenue divided by production budget: **Bust** for a ratio ≤1, **Moderate success** for a ratio >1 and <2.5, and **Hit** for a ratio ≥2.5. These categories describe revenue relative to production budget, rather than audited profitability.

## Methodology

The TMDB sample contained 14,509 movies released from 1990 through 2025. The IMDb table contained 764,246 movie–director pairs, with credits extending back to 1894. Non-movie records and records without usable director identities were filtered from the IMDb source. Joining on IMDb movie IDs produced 14,824 matched movie–director rows; grouping co-directors produced **13,276 unique movies**. The broader IMDb history supported career features that could include films released before 1990.

All 13,276 movies were retained for rating prediction. Financial classification used the **6,919-movie subset** with reported budgets ≥$250,000 and revenues ≥$1,000. Of the 6,357 excluded movies, 5,439 had unreported budgets; the other 918 failed the remaining budget or revenue requirements. Missing finances were not automatically labeled as Busts.

Feature engineering summarized directors' earlier experience, ratings, and financial outcomes, along with recent actor and company activity and franchise history. Reported budget was included as **log10 budget**. Current-movie ratings, financial labels, revenue, popularity, and vote counts were excluded from predictors. Missing values were handled within the modeling pipelines.

We compared linear and regularized regression, regularized logistic regression, random forests, gradient boosting, and KNN with and without PCA dimensionality reduction. Three expanding chronological validation folds compared predictors and settings within the training period before **November 18, 2017**. Preprocessing was learned within each training fold. Rating selection minimized average validation mean absolute error (MAE); financial selection maximized hit F1 among candidates meeting a 70% mean validation hit-precision goal. The selected setups were refitted on all training movies and evaluated on separate later test periods containing 3,871 rating movies and 1,384 financial movies.

The interactive Streamlit app presents predictions from Lasso for viewer ratings and L2-regularized logistic regression for financial categories, alongside actual outcomes and model comparisons. Its financial model uses a 65% predicted-hit probability threshold.

## Key Findings

Lasso had the lowest observed rating test MAE of **0.496** and an R² of **0.283**. Its MAE was 0.116 rating points, or approximately 19%, below the training-mean baseline of 0.612. Elastic Net performed similarly, with an MAE of 0.497.

Financial models achieved **45.5–46.7% test accuracy**, compared with 34.3% for the majority-class baseline, which predicted Hit for every movie. The app's logistic model achieved 46.2% accuracy, **64.7% hit precision**, 20.4% hit recall, and a macro F1 of 0.426. All financial models met the validation precision goal, but none reached 70% hit precision on the later test movies.

The financial tradeoff was substantial: the logistic model's hit F1 of **0.310** was below the always-Hit baseline's 0.511, while its precision and macro F1 exceeded that baseline's 34.3% and 0.170. More selective hit predictions missed many actual hits. Improvements therefore depended on the metric and the outcome being evaluated.

## Conclusion

The available characteristics and film histories supported some predictive improvement, but substantial uncertainty remained. Missing financial data restricted the classification cohort, and incomplete retrospective histories limited interpretation. Chronological evaluation assessed generalization to later movies, where performance and data distributions can differ; repeated test inspection also makes these findings exploratory.

The app makes these strengths and limitations accessible through interactive predictions and comparisons. Further work could improve financial coverage, evaluate additional predictors and diagnostics within training validation, and confirm performance on a fresh test period.

Supporting materials: [dataset codebook](../docs/CODEBOOK.md), [modeling guide](../modeling/README.md), and [application guide](../app/README.md).
