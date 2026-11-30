# DS 6021 Weekly Project Updates

**Project:** Movie Rating & Recommendation App

**Project repository:** [DS6021 Group 2 Final Project](https://github.com/DS-6021-Group-2/DS6021_Group2_FinalProject)

These entries record the team's progress at different stages. Earlier dataset counts and binary financial labels are historical; see the [project README](../README.md) and [codebook](CODEBOOK.md) for current datasets, models, and three-class definitions. December 4 activities are planned.

## Week 5

**Dates:** September 21–25

### Progress this week

- Identified the project requirements, timeline, and overall objectives.
- Created the group's GitHub repository.

### Challenges

- Following the suggested timeline while planning an application.

### Goals for next week

- Research datasets that could support the project.

## Weeks 6–7

**Dates:** September 29–October 12

### Progress this week

- Conducted individual research on potential datasets.

### Challenges

- Finding accessible data that would not require excessive cleaning.

### Goals for next week

- Continue researching suitable datasets.

## Weeks 8–9

**Dates:** October 12–26

### Progress this week

- Chose the TMDB and IMDb project idea and drafted an abstract proposal.
- Created group API credentials for data retrieval.
- Worked on GitHub setup.

### Challenges

- Combining TMDB and IMDb data.
- Pulling more than 14,000 TMDB observations took a long time. Saved the results as a CSV to avoid repeated API pulls.

### Goals for next week

- Pull and understand the data and potential variables.
- Identify four numeric and four categorical variables for consideration.
- Build at least one classification or regression model.

## Weeks 10–11

**Dates:** October 26–November 9

### Progress this week

- An earlier merge produced **14,280 movie–director rows**, grouped into **12,777 unique movies** after combining co-directors.
- Updated modeling tables contained **13,276 movies for rating prediction** and **6,919 for financial classification**, initially framed as hit/bust prediction. These counts reflect different dataset versions from the earlier merge.
- Performed feature engineering and built initial regression and classification models.
- Set an initial **70% hit-precision goal**, open to review based on the desired precision/recall/F1 tradeoff.
- Organized a data visualization folder with a notebook comparing model outputs and feature groups, and improved the READMEs.
- Added comments explaining feature engineering and data collection.

### Challenges

- Missing budgets for almost half of the movies.
- Zero-valued runtimes also required cleaning. Movies with unreported budgets were excluded from financial modeling.
- Initial models showed limited improvement over their baselines.
- Model results looked similar numerically and visually.

### Goals for next week

- Use at least two modeling techniques, such as linear/logistic regression and tree-based models, and start building the app.
- **Walt:** organize data visualizations and prepare GitHub/Streamlit application setup.
- Try classification and regression trees, Lasso, and Elastic Net regularization to improve the models.

## Week 12

**Dates:** November 9–13

### Progress this week

- Built the initial Streamlit application layout.
- Narrowed down the models and began presentation slides.
- Added a third financial category: **Moderate success**.
- Added model diagnostics, including multicollinearity checks.

### Challenges

- Model improvements remained limited.

### Goals for next week

- Include dimensionality reduction or unsupervised learning and explain its role. PCA with KNN was the proposed approach.
- Assign presentation slides and speaking roles.
- Complete the app and conduct a presentation dry run.

## Week 13

**Dates:** November 16–20

### Progress this week

- Finished the models and developed presentation slides.

### Challenges

- Cleaning up and organizing the repository.

### Goals by December 4

- Prepare and practice individual presentation sections.
- Complete the final tasks and deliverables listed below.

### Presentation plan

The planned session is **12 minutes**, including a 30-second buffer and three minutes for questions.

| Part | Presenter | Duration | Running time |
|---|---|---|---|
| Introduction & Executive Summary | Merasia | 1:30 | 0:00–1:30 |
| Data, Preparation & Exploration | Shuvam | 1:30 | 1:30–3:00 |
| Models & Results | Daniel | 1:30 | 3:00–4:30 |
| Tuning & Validation | Walt | 1:00 | 4:30–5:30 |
| Unsupervised Learning | Claire | 1:30 | 5:30–7:00 |
| App Demo | Walt | 1:00 | 7:00–8:00 |
| Conclusions | Shuvam | 0:30 | 8:00–8:30 |
| Buffer | — | 0:30 | 8:30–9:00 |
| Q&A | All | 3:00 | 9:00–12:00 |

### Final tasks and owners

| Task | Owner(s) |
|---|---|
| Review code/documentation for clarity and a consistent team voice; complete AI usage documentation | Daniel & Claire |
| Finalize the app | Walt & Shuvam |
| Finalize slides and verify reported statistics | Whole team |
| Practice the presentation | Whole team |
| Simplify code and pursue improvements over initial model accuracy, precision, and recall | Walt & Shuvam |
| Finalize READMEs | Daniel |
| Write the executive summary | Merasia, with team help |

- Finish all deliverables in [deliverables/](../deliverables/README.md) by **December 4**.
- Meet after the computation exam on **December 4**.

### Working presentation resources

- [Key Statistical Findings](https://docs.google.com/document/d/12KivC04apOyaQne_EhbOUYoLsSOwxlCHSMxOysDiXr0/edit?tab=t.0)
- [DS 6021 Group 2 presentation](https://docs.google.com/presentation/d/15IVmITjz-XiiffDt6W-zeDe8Q13dUxHe/edit?slide=id.h164154fce2df9932_0_363#slide=id.h164154fce2df9932_0_363)

## Week 14 and beyond

**Dates:** November 20–December 4

### Progress and scheduled work

- Presentation practice is scheduled for **December 4**.

### Challenges

- Not documented in the supplied update.

### Goals for next week

- Not documented in the supplied update. The December 4 submission plan and task assignments above remain the recorded next steps.
