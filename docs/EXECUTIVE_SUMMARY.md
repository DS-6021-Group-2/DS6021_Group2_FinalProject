# Reel Predictions Executive Summary

## Background

Understanding movie performance could help the film industry assess audiences will react to a film and financial risk involved in its creation. Our goal was to see how much of that can be predicted from a movie's characteristics and its director's track record. Our research question was: **How accurately can we predict a movie's TMDB viewer rating and classify its box-office performance as a Bust, Moderate success, or Hit using movie characteristics and its director's earlier film history?**

## Objective

We combined TMDB movie data with IMDb director histories to compare models for two outcomes: a numeric TMDB viewer rating on a **0–10 scale** and a financial category. Financial performance was defined using reported revenue divided by production budget: **Bust** for a ratio ≤ 1, **Moderate success** for a ratio > 1 and < 2.5, and **Hit** for a ratio ≥ 2.5. These categories describe revenue relative to production budget, rather than audited profitability.

## Methodology

The TMDB sample contained 14,509 movies released from 1990 through 2025. The IMDb table contained 764,246 movie–director pairs, with credits extending back to 1894. Non-movie records and records without usable director identities were filtered from the IMDb source. Joining on IMDb movie IDs produced 14,824 matched movie–director rows; grouping co-directors produced **13,276 unique movies**. Because IMDb credits go back over 100 years, director histories can include films from before 1990, even though the TMDB sample starts there.

All 13,276 movies were retained for rating prediction. Financial classification used the 6,919-movie subset with reported budgets ≥ $250,000 and revenues ≥ $1,000. Of the 6,357 excluded movies, 5,439 had unreported budgets; the other 918 failed the remaining budget or revenue requirements. Missing finances were not automatically labeled as Busts.

We engineered features summarizing each director's earlier films (how many, how they were rated, and how they did financially), along with recent actor and production company activity and franchise history. Budget enters the models as **log10 budget**. We left out anything that reflects the movie's own outcome: its rating, financial label, revenue, popularity, and vote count. Missing values are imputed inside the modeling pipelines.

We compared linear and regularized regression, regularized logistic regression, random forests, gradient boosting, and KNN with and without PCA dimensionality reduction. Three expanding chronological validation folds compared predictors and settings within the training period before **November 18, 2017**. Preprocessing was learned within each training fold. Rating selection minimized average validation mean absolute error (MAE); financial selection maximized hit F1 among candidates meeting a 70% mean validation hit-precision goal. The selected setups were refitted on all training movies and evaluated on separate later test periods containing 3,871 rating movies and 1,384 financial movies.

The interactive Streamlit app presents predictions from Lasso for viewer ratings and L2-regularized logistic regression for financial categories, alongside actual outcomes and model comparisons. Its financial model uses a 65% predicted-hit probability threshold.

## Key Findings

Lasso had the lowest observed rating test MAE of **0.496** and an R² of **0.283**. In other words, Lasso's predictions were off by 0.496 rating points on average. Its MAE was 0.116 rating points, or approximately 19%, below the training-mean baseline of 0.612. Elastic Net performed similarly, with an MAE of 0.497.

Financial models achieved **45.5–46.7% test accuracy**, compared with 34.3% for the majority-class baseline, which predicted Hit for every movie. The app's logistic model achieved 46.2% accuracy, **64.7% hit precision**, 20.4% hit recall, and a macro F1 of 0.426. All financial models met the validation precision goal, but none reached 70% hit precision on the later test movies.

The financial results involve a substantial tradeoff. When the logistic model predicts a hit, it is correct 64.7% of the time, compared with 34.3% for always guessing Hit. But it is highly selective, and catches only 20.4% of actual hits, leading its hit F1 (0.310) to be lower than the baseline's (0.511), even though its macro F1 is much higher (0.426 vs. 0.170). Whether this counts as an improvement depends on whether missing a hit or incorrectly predicting a hit is considered more costly.

## Conclusion

Movie characteristics and director history improve modestly on simple baselines. The rating model's error is about 19% lower than guessing the average, and the financial model is fairly precise when it predicts a hit but misses most of them.

These results have clear limitations. Only about half the movies had usable financial data, and the career histories are incomplete. Later movies can also differ from the ones the models were trained on. Because we looked at the test results more than once during the project, the findings are exploratory.

Further work would be to find financial data for more movies, test additional predictors using training validation only, and check the final models on a new set of unexamined movies.


Supporting materials: [dataset codebook](../docs/CODEBOOK.md), [modeling guide](../modeling/README.md), and [application guide](../app/README.md).
