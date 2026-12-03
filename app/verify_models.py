"""Read-only consistency and UI checks. AI-assisted; run with the project Python environment from repo root."""
from pathlib import Path
import hashlib
import json
import sys
import types
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.model_utils import class_probabilities, predict_classes, CLASS_LABELS, ROOT, load_movie_catalog, load_comparisons, load_prediction_models, model_description


def rendered_comparison(at, key):
    """Read the displayed table so rounded values and percentage units are checked."""
    markup = next(item.value for item in at.markdown if f'data-table="{key}"' in item.value)
    table = ElementTree.fromstring(markup).find('table')
    return {row.attrib['data-model']: {cell.attrib['data-metric']: ''.join(cell.itertext())
                                      for cell in row.findall('td')}
            for row in table.findall('tbody/tr')}


def verify():
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'data').glob('*.csv')}
    inventory = {str(p.relative_to(ROOT)) for p in (ROOT / 'modeling').glob('*/*.ipynb')}
    scores, statuses, _ = load_comparisons()
    # A fresh clone has only packaged results, not ignored local JSON reports.
    original_exists = Path.exists
    results_folder = ROOT / 'data_visualization/results'
    with patch.object(Path, 'exists', lambda path: False if path.is_relative_to(results_folder) else original_exists(path)):
        portable_scores, portable_statuses, _ = load_comparisons()
    pd.testing.assert_frame_equal(scores, portable_scores)
    pd.testing.assert_frame_equal(statuses, portable_statuses)
    assert set(statuses.Notebook) == inventory
    assert statuses.Status.eq('Verified saved results').all(), statuses.to_dict('records')
    packaged = json.loads((ROOT / 'app/artifacts/comparisons.json').read_text())
    expected_keys = {f"{Path(path).parent.name.removesuffix('_models')}/{Path(path).stem}" for path in inventory}
    assert set(packaged) == expected_keys, 'Packaged inventory differs from notebook inventory.'
    for key, report in packaged.items():
        task, _ = key.split('/')
        local_file = ROOT / f'data_visualization/results/{key}.json'
        if local_file.exists():
            current = json.loads(local_file.read_text())
            assert report['code_sha256'] == current['code_sha256']
            assert report['dataset_sha256'] == current['dataset_sha256']
            assert set(report['versions']) == set(current['versions'])
            for version in report['versions']:
                packaged_metrics = report['versions'][version]['test_metrics']
                local_metrics = current['versions'][version]['test_metrics']
                # Both reports must list the same metric names.
                assert set(packaged_metrics) == set(local_metrics), (key, version)
                for metric in packaged_metrics:
                    if 'Brier' in metric:
                        # Brier can differ in the last floating-point digit (about 1e-16), so allow a tiny tolerance.
                        assert abs(packaged_metrics[metric] - local_metrics[metric]) <= 1e-12, (key, version, metric)
                    else:
                        # Every other metric must still match exactly.
                        assert packaged_metrics[metric] == local_metrics[metric], (key, version, metric)
                assert report['versions'][version]['features'] == current['versions'][version]['features']
                assert report['versions'][version]['threshold'] == current['versions'][version]['threshold']
    print(f'PASS: all {len(inventory)} notebooks match the comparison inventory and packaged scores.')

    family = packaged['rating/linear_model']
    assert set(family['linear_variants']) == {'OLS', 'Ridge', 'Lasso', 'Elastic Net'}
    selected_variant = min(family['linear_variants'], key=lambda name:
        family['linear_variants'][name]['versions']['Selected']['validation']['MAE'])
    assert family['selected_variant'] == selected_variant
    for name, member in family['linear_variants'].items():
        assert member['notebook'] == 'modeling/rating_models/linear_model.ipynb'
        for field in ['code_sha256', 'dataset_sha256', 'dependencies_sha256', 'writer_sha256']:
            assert member[field] == family[field]
        if (ROOT / 'data_visualization/results/rating/linear_model.json').exists():
            local_member = json.loads((ROOT / 'data_visualization/results/rating/linear_model.json').read_text())['linear_variants'][name]
            for version in member['versions']:
                for field in ['test_metrics', 'train_metrics', 'validation', 'features', 'threshold']:
                    assert member['versions'][version][field] == local_member['versions'][version][field]

    models = load_prediction_models()
    rating_name = model_description(models['rating'][0])
    success_name = model_description(models['success'][0])
    estimators = {'OLS': 'LinearRegression', 'Ridge': 'Ridge', 'Lasso': 'Lasso', 'Elastic Net': 'ElasticNet'}
    assert type(models['rating'][0].named_steps['regression']).__name__ == estimators[selected_variant]
    assert models['rating'][1]['selected_variant'] == selected_variant
    assert Path(models['rating'][1]['notebook']).stem == 'linear_model'
    assert type(models['success'][0].named_steps['classifier']).__name__ == 'LogisticRegression'
    assert list(models['success'][0].classes_) == [0, 1, 2]
    assert models['success'][1]['outcome_schema'] == 'bust-moderate-hit-v1'
    for task, (pipeline, meta, frame) in models.items():
        rows = frame.loc[frame.release_date.ge(meta['cutoff'])]
        assert len(rows) == meta['test_count']
        assert frame.release_date.lt(meta['cutoff']).sum() == meta['train_count']
        inputs = rows[meta['input_columns']].copy()
        for column in meta['categorical_columns']:
            inputs[column] = inputs[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
        key = Path(meta['notebook']).stem
        # Full local reports supply per-movie reference predictions; packaged reports supply metrics.
        reference_file = ROOT / f'data_visualization/results/{task}/{key}.json'
        if task == 'rating':
            predicted = pipeline.predict(inputs)
            actual = rows.vote_average
            metrics = {'MAE': mean_absolute_error(actual, predicted),
                       'RMSE': np.sqrt(mean_squared_error(actual, predicted)), 'R2': r2_score(actual, predicted)}
            for name, value in metrics.items():
                np.testing.assert_allclose(value, meta['test_metrics'][name], rtol=0, atol=1e-10)
        else:
            probabilities = class_probabilities(pipeline, inputs)
            predicted = probabilities[:, 2]
        if reference_file.exists():
            reference = pd.DataFrame(json.loads(reference_file.read_text())['versions']['Selected']['predictions']).set_index('tmdb_id').loc[rows.tmdb_id]
            target = reference.predicted if task == 'rating' else reference.hit_probability
            np.testing.assert_allclose(predicted, target, rtol=0, atol=1e-9)
            if task == 'success':
                np.testing.assert_allclose(probabilities, reference[['bust_probability', 'moderate_probability', 'hit_probability']], rtol=0, atol=1e-9)
                np.testing.assert_array_equal(predict_classes(probabilities, meta['threshold']), reference.predicted)
        print(f'PASS: {task} pipeline matches recorded outputs on {len(rows):,} test movies.')

    catalog = load_movie_catalog()
    # A long-running Cloud process can retain the generic module from an old run.
    # The app must import its own package even when that stale name is present.
    previous_module = sys.modules.get('model_utils')
    sys.modules['model_utils'] = types.ModuleType('model_utils')
    try:
        at = AppTest.from_file(str(ROOT / 'app/app.py'), default_timeout=45).run()
    finally:
        if previous_module is None:
            sys.modules.pop('model_utils', None)
        else:
            sys.modules['model_utils'] = previous_module
    assert not at.exception, at.exception
    assert [tab.label for tab in at.tabs] == ['About the Project', 'Model Comparisons', 'Movie Predictions']
    assert any(m.label == 'Models in comparison' and m.value == str(len(inventory)) for m in at.metric)
    assert any(rating_name in item.value and success_name in item.value for item in at.markdown)
    assert any(rating_name == item.value for item in at.caption)
    assert any(success_name == item.value for item in at.caption)
    assert not any('Select a movie and click Predict' in item.value for item in at.caption)
    for task, name in [('rating', rating_name), ('success', success_name)]:
        table = rendered_comparison(at, f'{task}-test')
        assert name in table
        assert list(table)[0] == name
        assert list(table)[-1].startswith('Baseline')
        baseline = next(report['baseline_test_metrics'] for key, report in packaged.items() if key.startswith(task + '/'))
        for metric, shown in table[list(table)[-1]].items():
            expected = f'{baseline[metric]:.1%}' if metric in ['Hit precision', 'Hit recall', 'Moderate recall'] else f'{baseline[metric]:.3f}'
            assert shown == expected, (task, metric, shown, expected)
        for metric, shown in table[name].items():
            value = models[task][1]['test_metrics'][metric]
            expected = f'{value:.1%}' if metric in ['Hit precision', 'Hit recall', 'Moderate recall'] else f'{value:.3f}'
            assert shown == expected, (task, metric, shown, expected)
    assert any(item.label == 'Validation settings and additional test metrics' for item in at.expander)
    validation = rendered_comparison(at, 'success-validation')
    assert validation[success_name]['Threshold'] == f"{models['success'][1]['threshold']:.1%}"
    assert any(item.label == 'Linear model variants: OLS, Ridge, Lasso, Elastic Net' for item in at.expander)
    assert set(scores.loc[scores.Version.eq('Linear variant · Validation-selected'), 'Model']) == set(estimators)
    for display_version, report_version in [('Validation-selected', 'Selected'), ('Original', 'Original')]:
        at.selectbox(key='linear_version').set_value(display_version).run()
        assert not at.exception, at.exception
        table = rendered_comparison(at, 'rating-linear-variants')
        assert set(table) == set(estimators)
        for name, member in family['linear_variants'].items():
            assert table[name]['MAE'] == f"{member['versions'][report_version]['test_metrics']['MAE']:.3f}"
    at.selectbox(key='linear_version').set_value('Validation-selected').run()
    known = catalog.loc[catalog.success.notna()].iloc[0]
    at.selectbox(key='movie').set_value(int(known.tmdb_id)).run()
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any(m.label == 'Predicted viewer rating' and m.value != '—' for m in at.metric)
    assert any(m.label == 'Estimated hit probability' and m.value != '—' for m in at.metric)
    assert any(success_name == item.value for item in at.caption)
    assert any(f"Hit probability threshold: {models['success'][1]['threshold']:.0%}" in item.value for item in at.markdown)
    assert any('Below the hit threshold, the larger Bust or Moderate success probability determines the label.' == item.value for item in at.caption)
    alpha = models['rating'][1]['selected_parameters'].get('regression__alpha', getattr(models['rating'][0].named_steps['regression'], 'alpha', None))
    assert sum(item.label == 'Model details' for item in at.expander) == 2
    if alpha is not None:
        assert any(f'Alpha: {alpha:g}' in item.value for item in at.markdown)
        assert not any('Alpha' in item.value for item in at.caption)
    degree = models['rating'][0].get_params().get('preprocessor__numeric__polynomial__degree', 1)
    feature_description = 'Quadratic (degree 2) terms' if degree == 2 else 'Linear terms'
    assert any(f'Features: {feature_description}' in item.value for item in at.markdown)
    assert not any(feature_description in item.value for item in at.caption)
    at.toggle(key='show_actual').set_value(True).run()
    # Every actual financial class must be displayed with its correct meaning.
    for code, label in CLASS_LABELS.items():
        example = catalog.loc[catalog.success.eq(code)].iloc[0]
        at.selectbox(key='movie').set_value(int(example.tmdb_id)).run()
        assert any(m.label == 'Actual financial outcome' and m.value == label for m in at.metric)
        at.button[0].click().run()
        assert not at.exception, at.exception
        from app.model_utils import predict_movie
        result = predict_movie(int(example.tmdb_id), models)['success']
        np.testing.assert_allclose(sum(result['probabilities'].values()), 1, atol=1e-8)
        assert result['label'] in CLASS_LABELS.values()
        assert any('Predicted outcome: ' + result['label'] in item.value for item in at.markdown)
    missing = catalog.loc[catalog.success.isna()].iloc[0]
    at.selectbox(key='movie').set_value(int(missing.tmdb_id)).run()
    assert any(m.label == 'Predicted viewer rating' and m.value == '—' for m in at.metric)
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any(m.label == 'Predicted viewer rating' and m.value != '—' for m in at.metric)
    assert any(m.label == 'Estimated hit probability' and m.value == '—' for m in at.metric)
    assert any(m.label == 'Actual financial outcome' and m.value == 'Unavailable' for m in at.metric)
    training_id = int(models['rating'][2].loc[lambda d: d.release_date.lt('2017-11-18'), 'tmdb_id'].iloc[0])
    from app.model_utils import predict_movie
    try:
        predict_movie(training_id, models)
    except ValueError:
        pass
    else:
        raise AssertionError('Training movie must not enter the demo.')
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p, h in before.items())
    print('PASS: portable comparisons, linear-variant switching, real UI predictions, all three financial labels/probabilities, state reset, missing-finance handling, training exclusion, and unchanged CSVs.')


if __name__ == '__main__':
    verify()
