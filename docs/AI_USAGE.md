# Movie Success Prediction — Group 8: Generative AI Usage

Our team used generative AI to support development and understanding throughout the project. We used AI to help explain modeling concepts, debug errors, improve visualizations, and edit documentation. We established the research question, directed the analysis, and were responsible for the final interpretation and presentation of results.

The tools used included OpenAI Codex and Anthropic Claude.

## Claire: KNN, PCA, and Data Preparation

Claude Sonnet 5.5 Medium assisted Claire with implementing and debugging KNN models and incorporating PCA into preprocessing pipelines. It helped explain neighbor count, weighting methods, retained variance, and comparisons with and without dimensionality reduction. Additional assistance supported explanations of data collection, dataset merging, and preprocessing steps. Claude Sonnet 5.5 Medium also helped organize notebook commentary and interpret PCA results, including whether reducing the input dimensions improved predictive performance.

## Daniel: Documentation, Code Explanations, and Readability

Claude assisted Daniel with revising READMEs, comments, docstrings, and explanations throughout the repository. It helped clarify descriptions of data preparation, modeling procedures, diagnostics, and execution instructions. Additional assistance supported editing the codebook and executive summary for consistent terminology and readable explanations. This work focused on communicating how the project operates, what its variables and results mean, and how another reader could understand and reproduce the analysis.

## Merasia: IMDb Collection, Gradient Boosting, and Model Evaluation

Claude assisted Merasia with IMDb collection code, initial classification experiments, and gradient boosting implementation. It helped debug errors, explain tuning parameters, and revise search configurations for rating and financial-success models. Additional assistance supported graphs, notebook explanations, and interpretation of model comparisons. Claude also helped explain why broader parameter searches did or did not improve validation results and how those experiments related to the models retained in the project.

## Shuvam: Exploration, Feature Engineering, and Application Features

Claude assisted Shuvam with exploration, cleaning, feature engineering, and preparation of the modeling datasets. It helped troubleshoot transformations and explain predictors derived from movie characteristics and earlier film histories. Additional assistance supported logistic regression and random forest tuning and interpretation of evaluation metrics. Claude also helped revise the Streamlit application, including the “Beat the model” interaction, explanatory text, and comparisons between audience guesses, model predictions, and actual outcomes.

## Walt: Linear Modeling, Visualization, and Application Development

Codex assisted Walt with drafting and revising linear regression, Ridge, Lasso, and Elastic Net code. It helped implement tuning controls, chronological validation, feature-group comparisons, and model visualizations. Additional assistance supported the Streamlit interface, integration of saved prediction models, and repository organization. Codex helped troubleshoot deployment errors and run verification checks to confirm that application updates preserved predictions and datasets.

## Testing and Verification

The project includes automated checks for chronological splits, financial category boundaries, predictor exclusions, overlapping inputs, and consistency across datasets and models. These checks are implemented in the `tests/verify_*.py` scripts, described in the [verification guide](../tests/README.md).

Separate application checks in [app/verify_models.py](../app/verify_models.py) verify that saved models load correctly, reproduce recorded predictions, and display consistent comparison metrics. They also check the three financial labels and the handling of movies without usable financial information.

These checks provide evidence that the implementation behaves consistently. They do not establish that every modeling assumption is correct or that every historical feature was available before a movie’s release. These limitations are discussed alongside the results.

Relevant repository files contain AI-assistance notices, and verification procedures are documented in the [testing](../tests/README.md) and [application](../app/README.md) READMEs.

## Prompts and Project Instructions

AI requests were task-specific and refined through follow-up conversations as the project developed. They covered coding, debugging, explanations, visualization, and documentation. We did not use project-specific `CLAUDE.md` files or Claude Skills, and we did not retain a separate versioned record of prompts.
