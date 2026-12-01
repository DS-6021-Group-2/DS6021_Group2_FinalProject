# AI usage documentation

This document records how our team used artificial intelligence (AI) tools in the DS 6021 Group 2 final project, what those tools contributed, and how we reviewed and verified their output. The project question, modeling choices and conclusions remain the team's responsibility.

## 1. Summary

The team used Claude, developed by Anthropic, through both the Claude app and Claude Code. Claude helped debug code, review whether code was correct, correct grammar and sentence structure in the Markdown files, and improve the formatting of the Jupyter notebooks. Claude Code was also used to write updates to the Streamlit app, which the team checked with the project's verification scripts before merging them.

## 2. Tools used

| Tool | Access | Main purposes |
|---|---|---|
| Claude (Anthropic) | Claude app and Claude Code | Debugging, code review, grammar and sentence structure in Markdown, notebook formatting, and Streamlit app updates |

## 3. How Claude was used

- **Debugging.** Claude helped locate and explain errors in the Python scripts and notebooks and suggested fixes.
- **Code review.** Claude reviewed code for correctness and flagged problems such as bugs, inconsistent labels and reported numbers that did not match saved outputs.
- **Grammar and sentence structure.** Claude corrected grammar and sentence structure in the project's Markdown files, including the READMEs and the documents in `docs/`.
- **Notebook formatting.** Claude helped make the Jupyter notebooks easier to read by improving their formatting and layout.
- **Streamlit app updates.** Claude Code wrote code changes to the app in `app/`, including the optional "Beat the model" section, explanatory captions on the prediction and comparison tabs, and updates to `app/README.md`.

The following files carry an "AI-assisted" label in the repository.

- `app/app.py`, `app/model_utils.py`, `app/export_models.py`, `app/verify_models.py`, `app/README.md`
- `modeling/helpers/model_workflow.py`, `modeling/helpers/model_diagnostics.py`, `modeling/helpers/financial_outcomes.py`, `modeling/helpers/overlap_review.py`
- `modeling/DIAGNOSTICS.md`

## 4. How we reviewed and verified AI output

- `app/verify_models.py` checks the app's packaged models and scores against the model notebooks and runs Streamlit interface tests. It was run after each app change.
- The `tests/verify_*.py` scripts check the shared modeling helpers and project consistency.
- Numbers reported in the documentation were compared with saved notebook outputs and `app/artifacts/comparisons.json`.
- The Streamlit app updates described above were merged into the `main` branch through a pull request on GitHub.

## 5. Course policy

The team's AI use follows the DS 6021 course policy.
