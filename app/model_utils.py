"""Read-only app data access. AI-assisted; verified as described in README.md.

The app loads validated fitted estimators; training happens only in the offline exporter.
"""
from pathlib import Path
import hashlib
import importlib.util
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / 'modeling' / 'helpers'))
from financial_outcomes import CLASS_LABELS, class_probabilities, predict_classes
from project_policy import SUCCESS_MIN_VALIDATION_PRECISION
LABELS = {
    'linear_model': 'Linear models',
    'random_forest': 'Random Forest', 'gradient_boosting': 'Gradient Boosting',
    'knn': 'KNN', 'knn_pca': 'KNN + PCA', 'logistic_regression': 'Logistic regression',
}
VARIANTS = {'Original': 'Original', 'Settings only': 'Settings tuned',
            'Selected': 'Validation-selected', 'Before overlap trim': 'Before overlap trim'}


def model_description(pipeline):
    """Name the model family and actual fitted penalty at the same level of detail."""
    estimator = pipeline.steps[-1][1]
    name = type(estimator).__name__
    penalties = {'Ridge': 'L2 regularization (Ridge)',
                 'Lasso': 'L1 regularization (Lasso)',
                 'ElasticNet': 'L1 + L2 regularization (Elastic Net)'}
    if name == 'LinearRegression':
        return 'Linear regression · No regularization (OLS)'
    if name in penalties:
        return 'Linear regression · ' + penalties[name]
    if name == 'LogisticRegression':
        params = estimator.get_params()
        if params['C'] == float('inf'):
            penalty = 'No regularization'
        elif params['l1_ratio'] == 0:
            penalty = penalties['Ridge']
        elif params['l1_ratio'] == 1:
            penalty = penalties['Lasso']
        else:
            penalty = penalties['ElasticNet']
        return 'Logistic regression · ' + penalty
    return name


def load_movie_catalog():
    """Use existing canonical tables; missing financial labels remain unavailable."""
    rating = pd.read_csv(ROOT / 'data/model_data_rating.csv', parse_dates=['release_date'],
                         usecols=['tmdb_id', 'title_tmdb', 'release_date', 'runtime', 'vote_average'])
    success = pd.read_csv(ROOT / 'data/model_data_success.csv', usecols=['tmdb_id', 'success'])
    assert rating.tmdb_id.is_unique and success.tmdb_id.is_unique
    assert success.success.isin([0, 1, 2]).all()
    catalog = rating.merge(success, on='tmdb_id', how='left', validate='one_to_one')
    manifest = json.loads((ROOT / 'app/artifacts/manifest.json').read_text())
    cutoff = manifest['models']['rating']['cutoff']
    catalog = catalog.loc[catalog.release_date.ge(pd.Timestamp(cutoff))].copy()
    catalog['label'] = (catalog.title_tmdb.fillna('Untitled') + ' ('
                        + catalog.release_date.dt.year.astype(str) + ') · TMDB '
                        + catalog.tmdb_id.astype(str))
    return catalog.sort_values(['title_tmdb', 'tmdb_id'], kind='stable').reset_index(drop=True)


def load_comparisons(model_names=None):
    """Discover every model; exclude missing/stale results instead of inventing scores.

    Reuse project report checks, including dataset, code, and report-writer hashes.
    Cohort IDs distinguish test periods/populations that must not share a chart.
    """
    spec = importlib.util.spec_from_file_location('app_project_reports', ROOT / 'data_visualization/model_reports.py')
    report_tools = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report_tools)
    rows, statuses, cohorts = [], [], {}
    for task in ['rating', 'success']:
        for notebook in sorted((ROOT / f'modeling/{task}_models').glob('*.ipynb')):
            key = notebook.stem
            label = (model_names or {}).get((task, key), LABELS.get(key, key.replace('_', ' ').title()))
            try:
                local_report = ROOT / f'data_visualization/results/{task}/{key}.json'
                if local_report.exists():
                    report = report_tools.load_reports(task, [key], 'Selected')[key]
                else:
                    packaged = json.loads((ROOT / 'app/artifacts/comparisons.json').read_text())
                    if f'{task}/{key}' not in packaged:
                        raise FileNotFoundError('No packaged report for this model.')
                    report = packaged[f'{task}/{key}']
                    for path, expected in [(ROOT / report['dataset'], report['dataset_sha256']), (ROOT / 'data_visualization/model_reports.py', report['writer_sha256'])]:
                        if report_tools.file_hash(path) != expected:
                            raise ValueError('Packaged comparison is stale.')
                    if report_tools.notebook_code_hash(notebook) != report['code_sha256']:
                        raise ValueError('Packaged notebook comparison is stale.')
                if report.get('dependencies_sha256') != report_tools.dependency_hashes():
                    raise ValueError('Packaged shared helpers are stale.')
                if task == 'success' and report.get('outcome_schema') != 'bust-moderate-hit-v1':
                    raise ValueError('Binary scores cannot be used for the three-class task.')
                if 'linear_variants' in report:
                    members = report['linear_variants']
                    winner = min(members, key=lambda name: members[name]['versions']['Selected']['validation']['MAE'])
                    if winner != report['selected_variant'] or report['versions'] != members[winner]['versions']:
                        raise ValueError('Linear-family selection disagrees with validation results.')
                    label = (model_names or {}).get((task, key), f'Linear model ({winner})')
                    for member in members.values():
                        for field in ['notebook', 'code_sha256', 'dataset_sha256', 'dependencies_sha256', 'writer_sha256']:
                            if member[field] != report[field]:
                                raise ValueError('Linear variant provenance differs from its family.')
                if 'cohort_id' in report:
                    cohort = report['cohort_id']
                else:
                    signature = [report['dataset_sha256'], report['cutoff'], report['train_count'],
                                 sorted((p['tmdb_id'], p['actual'], p['release_date'])
                                        for p in report['versions']['Selected']['predictions'])]
                    cohort = hashlib.sha256(json.dumps(signature).encode()).hexdigest()[:12]
                cohorts[(task, cohort)] = {
                    'Dataset': report['dataset'], 'Training movies': report['train_count'],
                    'Test movies': report['test_count'], 'Test starts': report['cutoff'],
                }
                for variant, result in report['versions'].items():
                    if variant not in VARIANTS:
                        continue
                    row = {'Task': task, 'Model': label, 'Version': VARIANTS[variant],
                           'Cohort': cohort, 'Threshold': result['threshold'],
                           **result['test_metrics']}
                    if task == 'success':
                        # Mean validation hit precision, the score the 70% selection goal is checked against.
                        row['Validation hit precision'] = result['validation'].get('Hit precision')
                    rows.append(row)
                rows.append({'Task': task, 'Model': label, 'Version': 'Baseline', 'Cohort': cohort,
                             'Threshold': None, **report['baseline_test_metrics']})
                for name, member in report.get('linear_variants', {}).items():
                    for variant, result in member['versions'].items():
                        if variant in VARIANTS:
                            rows.append({'Task': task, 'Model': name,
                                         'Version': 'Linear variant · ' + VARIANTS[variant],
                                         'Cohort': cohort, 'Threshold': None,
                                         'Validation MAE': result['validation'].get('MAE'),
                                         'Family winner': name == report['selected_variant'],
                                         **result['test_metrics']})
                status = 'Verified saved results'
            except FileNotFoundError:
                status = 'Results unavailable — no saved report'
            except (ValueError, AssertionError, KeyError, TypeError, json.JSONDecodeError) as exc:
                status = f'Results unavailable — report is stale or invalid ({type(exc).__name__})'
            statuses.append({'Task': task, 'Model': label, 'Status': status,
                             'Notebook': str(notebook.relative_to(ROOT))})
    return pd.DataFrame(rows), pd.DataFrame(statuses), cohorts


def load_prediction_models(tasks=None):
    """Load only our packaged estimators after validating provenance and versions."""
    import joblib
    import sklearn
    import nbformat
    artifacts = ROOT / 'app/artifacts'
    manifest = json.loads((artifacts / 'manifest.json').read_text())
    if manifest['sklearn_version'] != sklearn.__version__:
        raise ValueError('Installed scikit-learn differs from the exported models. Use requirements.txt.')
    models = {}
    for task, meta in manifest['models'].items():
        if tasks is not None and task not in tasks:
            continue
        path = artifacts / meta['artifact']
        if path.parent != artifacts or hashlib.sha256(path.read_bytes()).hexdigest() != meta['artifact_sha256']:
            raise ValueError(f'{task} model artifact does not match its manifest.')
        if hashlib.sha256((ROOT / meta['dataset']).read_bytes()).hexdigest() != meta['dataset_sha256']:
            raise ValueError(f'{task} dataset changed since model export.')
        for name, expected in meta['dependencies_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError('Model helpers changed since export.')
        if task == 'success' and meta.get('outcome_schema') != 'bust-moderate-hit-v1':
            raise ValueError('Re-export the three-class financial model.')
        if task == 'rating':
            comparison = json.loads((artifacts / 'comparisons.json').read_text())['rating/linear_model']
            if meta.get('selected_variant') != comparison.get('selected_variant'):
                raise ValueError('Rating artifact differs from the selected linear variant.')
        nb = nbformat.read(ROOT / meta['notebook'], as_version=4)
        code = [c.source for c in nb.cells if c.cell_type == 'code']
        if hashlib.sha256(json.dumps(code, ensure_ascii=False).encode()).hexdigest() != meta['code_sha256']:
            raise ValueError(f'{task} notebook changed since model export.')
        assert not set(meta['input_columns']) & {'vote_average', 'success', 'revenue', 'revenue_to_budget', 'tmdb_id', 'imdb_id', 'title_tmdb', 'release_date'}
        frame = pd.read_csv(ROOT / meta['dataset'], parse_dates=['release_date'])
        assert frame.tmdb_id.is_unique
        # Joblib files are trusted project artifacts, never user uploads.
        models[task] = (joblib.load(path), meta, frame)
    return models


def predict_movie(movie_id, models):
    """Predict only eligible held-out movies; never fill in unknown financial labels."""
    result = {}
    for task, (pipeline, meta, frame) in models.items():
        rows = frame.loc[frame.tmdb_id.eq(movie_id)]
        if rows.empty:
            result[task] = {'unavailable': 'Movie is outside the financially eligible cohort because its budget or revenue '
                                           'is not reported or is below the project minimum (\\$250,000 budget, \\$1,000 revenue).'}
            continue
        if not rows.release_date.ge(pd.Timestamp(meta['cutoff'])).all():
            raise ValueError('The prediction demo is limited to later-test movies.')
        inputs = rows[meta['input_columns']].copy()
        for column in meta['categorical_columns']:
            inputs[column] = inputs[column].map(lambda value: str(value) if pd.notna(value) else float('nan'))
        if task == 'rating':
            result[task] = {'rating': float(pipeline.predict(inputs)[0])}
        else:
            probabilities = class_probabilities(pipeline, inputs)
            predicted_class = int(predict_classes(probabilities, meta['threshold'])[0])
            result[task] = {'probability': float(probabilities[0, 2]),
                            'probabilities': {label: float(probabilities[0, code]) for code, label in CLASS_LABELS.items()},
                            'class': predicted_class, 'label': CLASS_LABELS[predicted_class],
                            'threshold': meta['threshold']}
    return result
