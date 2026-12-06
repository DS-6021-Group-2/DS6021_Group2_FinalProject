# AI usage documentation

This document records how our team used artificial intelligence (AI) tools in Movie Success Prediction, the DS 6021 Group 8 final project, and what those tools contributed. The project question, modeling choices and conclusions remain the team's responsibility.

## 1. Summary

The team used OpenAI Codex and Anthropic Claude through the Claude app and Claude Code. Assistance included drafting and revising code, debugging, explanations of modeling methods, review of saved results, and clearer writing in documentation and notebooks. AI also helped build and update the Streamlit app and run the project's verification scripts. The linked presentation identifies Gemini-generated slide content as well.

## 2. Tools used

| Tool | Access | Main purposes |
|---|---|---|
| Claude (Anthropic) | Claude app and Claude Code | Debugging, code review, grammar and sentence structure in Markdown, notebook formatting, and Streamlit app updates |
| Codex (OpenAI) | Codex coding assistant | Model and preprocessing code, tuning and diagnostics, visualizations, Streamlit integration, repository organization, documentation, and verification |
| Gemini (Google) | Presentation assistance | Slide content/layout assistance identified in the [linked presentation](https://docs.google.com/presentation/d/15IVmITjz-XiiffDt6W-zeDe8Q13dUxHe/edit) |

## 3. How AI was used

- **Debugging.** Claude helped locate and explain errors in the Python scripts and notebooks and suggested fixes.
- **Code review.** Claude reviewed code for correctness and flagged problems such as bugs, inconsistent labels and reported numbers that did not match saved outputs.
- **Grammar and sentence structure.** Claude corrected grammar and sentence structure in the project's Markdown files, including the READMEs and the documents in `docs/`.
- **Notebook formatting.** Claude helped make the Jupyter notebooks easier to read by improving their formatting and layout.
- **Streamlit app updates.** Claude Code wrote code changes to the app in `app/`, including the optional "Beat the model" section, explanatory captions on the prediction and comparison tabs, and updates to `app/README.md`.
- **Modeling and visualization.** Codex helped draft and revise regression and classification notebooks, shared validation and diagnostic code, feature-history experiments, and comparison graphs. This included code generation as well as explanations, debugging, and refactoring.
- **Integration and reproducibility.** Codex helped connect saved pipelines to the app, reorganize repository paths, check predictions and recorded scores, and repair source-fingerprint metadata after verified wording-only edits. These repairs preserved fitted model weights, datasets, and predictive results.
- **Experiment records.** Codex helped assemble the tracked experiment logs from saved reports, notebook outputs, and Git history, separating historical binary experiments from the final three-class models.

AI-assisted code is identified by notices in the relevant notebooks and Python files. The notices indicate assistance or revisions, not that AI independently completed every part of a file. Main affected areas include:

- `app/app.py`, `app/model_utils.py`, `app/export_models.py`, `app/verify_models.py`, `app/README.md`
- `modeling/helpers/model_workflow.py`, `modeling/helpers/model_diagnostics.py`, `modeling/helpers/financial_outcomes.py`, `modeling/helpers/overlap_review.py`
- `modeling/DIAGNOSTICS.md`
- The notebooks under `modeling/`, `data_visualization/`, `data_processing/`, and `feature_engineering/`, including AI-assisted revisions to existing team code.
- Data-processing Python utilities, the director-history comparison helper, and the verification scripts under `tests/`.

## 4. How we reviewed and verified AI output

- `app/verify_models.py` checks the app's packaged models and scores against the model notebooks and runs Streamlit interface tests. It verifies both saved pipelines against the recorded outputs for 3,871 rating and 1,384 financial test movies, along with class labels and missing-finance behavior.
- The `tests/verify_*.py` scripts check the shared modeling helpers and project consistency.
- Numbers reported in the documentation were compared with saved notebook outputs and `app/artifacts/comparisons.json`.
- Updates reached `main` through team pull requests and direct commits after verification. The experiment logs document selection rules, results, and limitations.
- These programmed checks establish implementation consistency; they do not prove that every assumption is correct or that all retrospective history values were available before release.

## 5. Prompts and project instructions

Requests were task-specific and refined through follow-up conversations. The team did not use project-specific `CLAUDE.md` files or Claude Skills and did not retain a separate versioned prompt record.

## 6. Responsibility and limitations

The team remains responsible for checking AI-assisted code, understanding the methods, and explaining the conclusions. This record and the testing instructions document the assistance and review required by the final-project rubric.
