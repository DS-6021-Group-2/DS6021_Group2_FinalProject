# Verification checks

These optional scripts check the project; normal training and app startup do not require running them. Run from the project root using the project Python environment.

| Script | Checks |
|---|---|
| `verify_diagnostics.py` | VIF calculations, exact dependencies and constants. |
| `verify_financial_outcomes.py` | Bust/moderate/hit boundaries, metrics and dataset agreement. |
| `verify_model_workflow.py` | Chronological splits, input safeguards and ensuring test outcomes do not affect model selection. |
| `verify_overlap_review.py` | Trimming tolerances, precision guards and duplicate column removal. |
| `verify_project_consistency.py` | Shared labels, goals, dates and model inputs. |

```bash
python tests/verify_diagnostics.py
python tests/verify_financial_outcomes.py
python tests/verify_model_workflow.py
python tests/verify_overlap_review.py
python tests/verify_project_consistency.py --artifacts
```

The workflow check fits small synthetic models in a temporary directory. The artifact check reads existing reports or packaged app results; it does not retrain project models.

The separate app/UI check is in `app/verify_models.py`.
