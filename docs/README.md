# Movie Success Prediction: Documentation

**UVA DS 6021 · Group 8**

- [Codebook](CODEBOOK.md): datasets, variables, targets, and limitations.
- [Project log](PROJECT_LOG.md): weekly updates, presentation roles, and final submission tasks.
- [AI usage](AI_USAGE.md): AI tools used, how they were used.
- [Executive summary](EXECUTIVE_SUMMARY.md): methods, verified findings, and limitations of the project.
- [Experiment logs](experiments/README.md): comparisons, validation evidence, decisions, and earlier binary experiments.

## Experimentation

The logs preserve the evidence and explanations behind modeling decisions, including experiments condensed out of the five-section notebooks.

| Log | What it documents |
|---|---|
| [Viewer ratings](experiments/rating_experiments.md) | Settings and feature comparisons for all rating methods, overlap removal, PCA, and director history. |
| [Financial success](experiments/success_experiments.md) | Final three-class models, precision requirements, thresholds, feature groups, and dimensionality reduction. |
| [Historical binary experiments](experiments/historical_binary_experiments.md) | Earlier two-class comparisons of fold counts, precision requirements, predictor lists, and parameter grids. |

Each log identifies its sources and distinguishes validation evidence from test results. The [experiment guide](experiments/README.md) explains reproduction and the limits of the saved records.

See the [project README](../README.md) for setup, verified findings, and navigation.
