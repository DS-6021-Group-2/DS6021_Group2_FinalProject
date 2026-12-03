"""Streamlit layout for the DS 6021 project. AI-assisted; see README.md."""
from pathlib import Path
from html import escape
import sys

import pandas as pd
import streamlit as st

# Use the project package instead of a generic module cached by an older app run.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# Reload helpers each run so a Cloud auto-update cannot keep an older copy in memory.
import importlib
import app.model_utils
importlib.reload(app.model_utils)
from app.model_utils import CLASS_LABELS, SUCCESS_MIN_VALIDATION_PRECISION, ROOT, VARIANTS, load_movie_catalog, load_comparisons, load_prediction_models, predict_movie, model_description

st.set_page_config(page_title='Movie Potential | DS 6021', page_icon='🎬', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1200px; padding-top: 2rem;}
.hero {background: linear-gradient(115deg,#102b35,#174e56); color:#fff;
       padding:2rem 2.3rem; border-radius:18px; margin-bottom:1.4rem;}
.hero .eyebrow {color:#a9e0d8; letter-spacing:.16em; font-size:.75rem; font-weight:700;}
.hero h1 {color:#fff; font-size:2.7rem; margin:.35rem 0; padding:0;}
.hero p {color:#d2e5e7; max-width:680px; margin:.4rem 0;}
div[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;}
button[data-baseweb="tab"] {font-weight:600;}
.comparison-scroll {overflow-x:auto; border:1px solid #d9e2e8; border-radius:12px; margin:1rem 0;}
.model-comparison {border-collapse:collapse; width:100%; min-width:650px; color:#1e3447; background:#fff;}
.comparison-scroll .model-comparison > caption {text-align:left; padding:14px 16px; font-weight:700; font-size:1.1rem; color:#f8fafc; background:#173d4c;}
.comparison-scroll .model-comparison th, .comparison-scroll .model-comparison td {padding:16px 14px; border-top:1px solid #e2e8ed; text-align:right; font-size:1rem; font-variant-numeric:tabular-nums;}
.comparison-scroll .model-comparison thead th {background:#edf2f7; color:#264359; font-size:.95rem; vertical-align:bottom;}
.comparison-scroll .model-comparison th:first-child {text-align:left; width:34%; min-width:240px;}
.comparison-scroll .model-comparison tbody th {font-weight:normal; vertical-align:middle;}
.model-comparison .comparison-model-name {display:block; font-size:1.2rem; font-weight:700; line-height:1.35; overflow-wrap:anywhere;}
.model-comparison .comparison-model-detail {display:block; font-size:.9rem; line-height:1.4; margin-top:5px; color:#536b7e;}
.model-comparison .prediction-model {background:#edf8f5;}
.model-comparison .comparison-badge {display:inline-block; margin-top:7px; padding:3px 8px; background:#d3eee5; color:#155c48; border-radius:5px; font-size:.78rem; font-weight:650;}
.model-comparison .baseline-row {background:#f3f5f7; border-top:2px solid #cad5df;}
</style>
<div class="hero"><div class="eyebrow">DS 6021 · GROUP 2</div>
<h1>Movie Potential</h1><p>Two perspectives on a movie: how viewers rate it, and how it performs at the box office.</p></div>''', unsafe_allow_html=True)


def comparison_table(frame, columns, title, table_key, percentages=(), highlight_model=None,
                     highlight_label='Used for predictions'):
    """Readable, escaped HTML table; formatting never changes the saved scores."""
    rows = []
    for _, row in frame.iterrows():
        name = str(row['Model'])
        baseline = row.get('Type') == 'Baseline'
        primary, _, detail = name.partition(' · ')
        if baseline:
            primary, detail = 'Baseline', name.removeprefix('Baseline (').removesuffix(')')
        elif 'regularization (' in detail and detail.endswith(')'):
            detail, variant = detail.rsplit(' (', 1)
            primary += f' ({variant[:-1]})'
        selected = name == highlight_model
        style = 'baseline-row' if baseline else 'prediction-model' if selected else ''
        model = f'<span class="comparison-model-name">{escape(primary)}</span>'
        if detail:
            model += f'<span class="comparison-model-detail">{escape(detail)}</span>'
        if selected:
            model += f'<span class="comparison-badge">{escape(highlight_label)}</span>'
        cells = [f'<th scope="row">{model}</th>']
        for key in columns:
            value = row[key]
            if pd.isna(value):
                shown = '—'
            elif key == 'Family winner':
                shown = 'Selected' if value else '—'
            else:
                shown = f'{value:.1%}' if key in percentages else f'{value:.3f}'
            cells.append(f'<td data-metric="{escape(key, quote=True)}">{escape(shown)}</td>')
        rows.append(f'<tr class="{style}" data-model="{escape(name, quote=True)}">' + ''.join(cells) + '</tr>')
    headers = '<th scope="col">Model</th>' + ''.join(
        f'<th scope="col">{escape(label)}</th>' for label in columns.values())
    st.markdown(f'<div class="comparison-scroll" role="region" aria-label="{escape(title, quote=True)}" tabindex="0">'
                f'<table class="model-comparison" data-table="{escape(table_key, quote=True)}">'
                f'<caption>{escape(title)}</caption><thead><tr>{headers}</tr></thead>'
                '<tbody>' + ''.join(rows) + '</tbody></table></div>', unsafe_allow_html=True)


# Cache by file modification signatures so existing results refresh without retraining.
def input_signature():
    paths = [ROOT / 'app/model_utils.py', ROOT / 'data/model_data_rating.csv', ROOT / 'data/model_data_success.csv',
             ROOT / 'data_visualization/model_reports.py', ROOT / 'modeling/helpers/financial_outcomes.py',
             ROOT / 'modeling/helpers/model_diagnostics.py', ROOT / 'modeling/helpers/overlap_review.py',
             ROOT / 'modeling/helpers/model_workflow.py', ROOT / 'modeling/helpers/project_policy.py']
    paths += list((ROOT / 'app/artifacts').glob('*'))
    paths += list((ROOT / 'modeling').glob('*/*.ipynb'))
    paths += list((ROOT / 'data_visualization/results').glob('*/*.json'))
    return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(paths) if p.exists())

@st.cache_data(show_spinner=False)
def read_inputs(signature, model_names):
    return load_movie_catalog(), load_comparisons(model_names=model_names)

@st.cache_resource(show_spinner=False)
def read_models(signature):
    return load_prediction_models()

try:
    fitted_models = read_models(input_signature())
    rating_name = model_description(fitted_models['rating'][0])
    success_name = model_description(fitted_models['success'][0])
    model_names = {('rating', 'linear_model'): rating_name,
                   ('success', 'logistic_regression'): success_name}
    catalog, (scores, statuses, cohorts) = read_inputs(input_signature(), model_names)
    rating_meta = fitted_models['rating'][1]
    rating_params = rating_meta['selected_parameters']
    degree = rating_params.get('preprocessor__numeric__polynomial__degree', 1)
    rating_details = 'Quadratic (degree 2) terms' if degree == 2 else 'Linear terms'
    rating_alpha = fitted_models['rating'][0].get_params().get('regression__alpha')
    success_meta = fitted_models['success'][1]

except (OSError, ValueError, AssertionError, KeyError) as exc:
    st.error(f'Project data could not be loaded ({type(exc).__name__}). Check the saved model CSVs and app README.')
    st.stop()

with st.sidebar:
    st.title('Movie Potential')
    st.caption('A movie prediction research project')
    st.success('Live model predictions · later-test movies only.')
    st.markdown(f'**Prediction models**\n\nRatings → {rating_name}\n\nBust / Moderate success / Hit → {success_name}')
    st.caption('Linear predicts a rating, and logistic predicts category probabilities. L1 (Lasso) and L2 (Ridge) describe how their weights are regularized.')
    st.caption('Models are fitted offline. Opening the app never trains them.')

summary = st.columns(3)
summary[0].metric('Rated test movies', f'{len(catalog):,}')
summary[1].metric('Finance-eligible test movies', f'{catalog.success.notna().sum():,}')
summary[2].metric('Models in comparison', str(len(statuses)))
about_tab, compare_tab, predict_tab = st.tabs(['About the Project', 'Model Comparisons', 'Movie Predictions'])

with predict_tab:
    st.subheader('Explore a movie')
    st.caption('Search by title or TMDB ID. Choose a held-out movie to generate real model predictions, then reveal its actual outcomes.')
    labels = catalog.set_index('tmdb_id')['label'].to_dict()
    movie_id = st.selectbox('Choose a movie', options=catalog.tmdb_id.tolist(),
                            format_func=labels.get, index=None, placeholder='Start typing a movie title…', key='movie')

    # Beat the model: optional guesses the user enters before clicking Predict.
    user_rating = None
    user_outcome = None
    if movie_id is not None:
        movie = catalog.loc[catalog.tmdb_id.eq(movie_id)].iloc[0]
        st.markdown('**Beat the model (optional).** Enter your own prediction before clicking Predict.')
        guess_left, guess_right = st.columns(2)
        # Widget keys include the movie ID, so the guesses reset when a different movie is chosen.
        user_rating = guess_left.number_input('Your viewer rating (0 to 10)', min_value=0.0, max_value=10.0,
                                              value=None, step=0.1, format='%.1f', placeholder='Leave blank to skip',
                                              key=f'guess_rating_{movie_id}')
        if pd.notna(movie.success):
            user_outcome = guess_right.selectbox('Your box-office outcome', list(CLASS_LABELS.values()), index=None,
                                                 placeholder='Leave blank to skip', key=f'guess_outcome_{movie_id}')
        else:
            guess_right.caption('A box-office guess is not available because this movie is outside the financially eligible cohort.')

    clicked = st.button('Predict', type='primary', disabled=movie_id is None)
    if clicked:
        try:
            with st.spinner('Generating predictions…'):
                prediction = predict_movie(movie_id, read_models(input_signature()))
            # Lock the guesses together with the prediction, so later edits cannot change them.
            # Round the rating guess to one decimal, the same precision "Your prediction" shows.
            locked_rating = round(user_rating, 1) if user_rating is not None else None
            locked_guess = {'rating': locked_rating, 'outcome': user_outcome}
            st.session_state['movie_prediction'] = (movie_id, input_signature(), prediction, locked_guess)
        except (OSError, ValueError, KeyError, AssertionError) as exc:
            st.session_state.pop('movie_prediction', None)
            st.error(f'Predictions unavailable: {exc}')
    stored = st.session_state.get('movie_prediction')
    prediction = stored[2] if stored and stored[0] == movie_id and stored[1] == input_signature() else None
    # A prediction saved by an older app version has no guess entry, so treat it as no guess.
    guess = stored[3] if prediction and len(stored) > 3 else None
    if movie_id is not None:
        st.subheader(movie.title_tmdb)
        runtime = f'{movie.runtime:g} min' if pd.notna(movie.runtime) else 'Runtime unavailable'
        # Write the day as a plain number so dates read "February 5, 2020", not "February 05, 2020".
        release = movie.release_date
        st.caption(f"Released {release:%B} {release.day}, {release.year} · {runtime}")
        # Show the locked guesses, if the user entered any, right under the release line.
        if guess is not None:
            guess_parts = []
            if guess['rating'] is not None:
                guess_parts.append(f"{guess['rating']:.1f} / 10 viewer rating")
            if guess['outcome'] is not None:
                guess_parts.append(guess['outcome'])
            if guess_parts:
                st.markdown('**Your prediction** · ' + ' · '.join(guess_parts))

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.caption('VIEWER RESPONSE')
        st.metric('Predicted viewer rating', f"{prediction['rating']['rating']:.2f} / 10" if prediction else '—')
        st.caption(rating_name)
        with st.expander('Model details', expanded=False):
            st.write(f'Features: {rating_details}')
            if rating_alpha is not None:
                st.write(f'Alpha: {rating_alpha:g}')
    with right, st.container(border=True):
        st.caption('BOX-OFFICE PERFORMANCE')
        financial = prediction.get('success') if prediction else None
        st.metric('Estimated hit probability', f"{financial['probability']:.1%}" if financial and 'probability' in financial else '—')
        if financial and 'probability' in financial:
            st.markdown(f"**Predicted outcome: {financial['label']}**")
            st.write(' · '.join(f'{label}: {probability:.1%}' for label, probability in financial['probabilities'].items()))
            # Explain the label when Hit has the largest probability but is still below the hit threshold.
            probabilities = financial['probabilities']
            largest_class = max(probabilities, key=probabilities.get)
            if largest_class == 'Hit' and financial['label'] != 'Hit':
                st.caption(f"Hit has the largest probability for this movie, but it is below the {financial['threshold']:.0%} "
                           f"threshold the model needs to label a movie a Hit. The label therefore goes to the larger of "
                           f"the Bust and Moderate success probabilities.")
        elif financial:
            st.caption(financial['unavailable'])
        st.caption(success_name)
        with st.expander('Model details', expanded=False):
            st.write(f"Hit probability threshold: {success_meta['threshold']:.0%}")
            st.caption('Below the hit threshold, the larger Bust or Moderate success probability determines the label.')
    show_actual = st.toggle('Show actual results', key='show_actual')
    if show_actual and movie_id is None:
        st.info('Choose a movie to view its actual outcomes.')
    elif show_actual:
        a, b = st.columns(2)
        a.metric('Actual TMDB viewer rating', f'{movie.vote_average:.2f} / 10')
        outcome = 'Unavailable' if pd.isna(movie.success) else CLASS_LABELS[int(movie.success)]
        b.metric('Actual financial outcome', outcome)
        if pd.isna(movie.success):
            st.caption('This movie is outside the financially eligible cohort. Missing or insufficient financial data is not labeled as a bust.')

        # Beat the model: compare the locked guesses with the model once both exist.
        if guess is not None and guess['rating'] is not None:
            # Use the ratings exactly as shown on screen (two decimals), so the gaps match what the user sees.
            shown_actual = round(movie.vote_average, 2)
            shown_model = round(prediction['rating']['rating'], 2)
            user_error = round(abs(guess['rating'] - shown_actual), 2)
            model_error = round(abs(shown_model - shown_actual), 2)
            details = (f'Your guess was {user_error:.2f} points from the actual rating, '
                       f'and the model was {model_error:.2f} points away.')
            if user_error < model_error:
                st.success('You beat the model on viewer rating. ' + details)
            elif user_error == model_error:
                st.info('You tied the model on viewer rating. ' + details)
            else:
                st.info('The model beat you on viewer rating. ' + details)
        if guess is not None and guess['outcome'] is not None and pd.notna(movie.success):
            actual_label = CLASS_LABELS[int(movie.success)]
            model_label = prediction['success']['label']
            user_correct = guess['outcome'] == actual_label
            model_correct = model_label == actual_label
            if user_correct and not model_correct:
                st.success(f'You beat the model on box office. You picked {actual_label} correctly, and the model picked {model_label}.')
            elif model_correct and not user_correct:
                st.info(f"The model beat you on box office. The model picked {actual_label} correctly, and you picked {guess['outcome']}.")
            elif user_correct and model_correct:
                st.info(f'You tied the model on box office. You both picked the actual outcome, {actual_label}.')
            else:
                st.info(f"Neither you nor the model picked the actual outcome, {actual_label}. "
                        f"You picked {guess['outcome']}, and the model picked {model_label}.")
    st.caption('Project benchmark: Bust: revenue/budget ≤1. Moderate success: 1<ratio<2.5. Hit: ratio ≥2.5. This is a revenue-to-budget label, not audited profitability.')

with compare_tab:
    st.subheader('How do the models compare?')
    st.write('Explore every implemented model, including KNN with PCA. These are saved later-test scores, not live predictions.')
    st.info('Compare models only on matching datasets and test periods. Each chart below is restricted to one verified evaluation cohort. Validation selects settings, and later-test scores describe performance.')
    for task, title in [('rating', 'Viewer rating models'), ('success', 'Financial success models')]:
        st.markdown(f'### {title}')
        task_scores = scores.loc[scores.Task.eq(task)].copy() if not scores.empty else pd.DataFrame()
        task_status = statuses.loc[statuses.Task.eq(task)].copy()
        unavailable = task_status.loc[~task_status.Status.eq('Verified saved results')]
        if task_scores.empty:
            st.warning('Saved results are unavailable. Models are listed below, but no scores have been filled in.')
            st.dataframe(task_status[['Model', 'Status']], hide_index=True, width='stretch')
            continue
        cohort_ids = task_scores.Cohort.drop_duplicates().tolist()
        if len(cohort_ids) > 1:
            st.warning('Multiple evaluation cohorts found. Choose one, because results from different cohorts are not combined.')
        cohort = st.selectbox('Evaluation cohort', cohort_ids, key=f'{task}_cohort',
                              format_func=lambda k, current_task=task: f"{cohorts[(current_task,k)]['Test movies']:,} test movies · from {cohorts[(current_task,k)]['Test starts']} · {k}")
        details = cohorts[(task, cohort)]
        st.caption(f"{details['Dataset']} · {details['Training movies']:,} training / {details['Test movies']:,} test movies · test starts {details['Test starts']}")
        in_cohort = task_scores.loc[task_scores.Cohort.eq(cohort)]
        baseline_name = 'Baseline (predicts mean rating)' if task == 'rating' else 'Baseline (predicts most common class)'
        tuned = in_cohort.loc[in_cohort.Version.eq('Validation-selected')].assign(Type='Tuned model')
        baseline = in_cohort.loc[in_cohort.Version.eq('Baseline')].head(1).assign(Model=baseline_name, Type='Baseline')
        prediction_name = rating_name if task == 'rating' else success_name
        served = tuned.loc[tuned.Model.eq(prediction_name)]
        alternatives = tuned.loc[~tuned.Model.eq(prediction_name)]
        filtered = pd.concat([served, alternatives, baseline], ignore_index=True)
        metrics = ['MAE', 'RMSE', 'R2'] if task == 'rating' else ['Macro F1', 'Moderate recall', 'Moderate F1', 'Hit precision', 'Hit recall', 'Hit F1', 'Accuracy', 'Balanced accuracy', 'ROC AUC', 'Multiclass ROC AUC']
        if tuned.empty:
            st.info('No tuned-model results are saved for this cohort.')
        else:
            if task == 'rating':
                comparison_table(filtered, {'MAE': 'MAE ↓', 'RMSE': 'RMSE ↓', 'R2': 'R² ↑'},
                                 'Viewer ratings · later-test scores', 'rating-test', highlight_model=prediction_name)
                st.caption('Lower MAE/RMSE is better; higher R² is better. Errors are in rating points on the 0–10 scale.')
            else:
                comparison_table(filtered, {'Macro F1': 'Macro F1 ↑', 'Hit precision': 'Hit precision ↑',
                                           'Hit recall': 'Hit recall ↑', 'Hit F1': 'Hit F1 ↑',
                                           'Moderate recall': 'Moderate recall ↑'},
                                 'Financial success · later-test scores', 'success-test',
                                 percentages={'Hit precision', 'Hit recall', 'Moderate recall'}, highlight_model=prediction_name)
                st.caption('Higher is better. F1 scores run from 0 to 1; precision and recall are percentages. Macro F1 gives all three categories equal weight.')
                with st.expander('Validation settings and additional test metrics'):
                    st.write('Validation scores were used to choose settings. The test scores above measure performance on separate later movies.')
                    comparison_table(tuned, {'Threshold': 'Hit probability threshold',
                                             'Validation hit precision': 'Mean validation hit precision'},
                                     'Validation settings · goal: at least 70% mean hit precision', 'success-validation',
                                     percentages={'Threshold', 'Validation hit precision'})
                    comparison_table(filtered, {'Accuracy': 'Accuracy ↑', 'Balanced accuracy': 'Balanced accuracy ↑',
                                                'Moderate F1': 'Moderate F1 ↑', 'ROC AUC': 'Hit vs rest AUC ↑',
                                                'Multiclass ROC AUC': 'Multiclass AUC ↑'},
                                     'Additional later-test scores', 'success-additional',
                                     percentages={'Accuracy', 'Balanced accuracy'}, highlight_model=prediction_name)
            st.caption('The tinted row marks the model used in Movie Predictions. The gray baseline row provides a simple reference; it is not a trained movie-feature model.')
            with st.expander('Full results table · sort or download'):
                columns = ['Model'] + (['Threshold', 'Validation hit precision'] if task == 'success' else []) + metrics
                full_results = filtered[columns].rename(columns={'R2': 'R²'})
                st.dataframe(full_results, hide_index=True, width='stretch',
                             column_config={column: st.column_config.NumberColumn(format='%.3f')
                                            for column in full_results.columns if column != 'Model'})
            metric = st.selectbox('Chart metric', metrics, key=f'{task}_metric', format_func=lambda x: 'R²' if x == 'R2' else x)
            st.bar_chart(filtered, x='Model', y=metric, color='Type', horizontal=True,
                         x_label='Model', y_label='R²' if metric == 'R2' else metric)
        st.caption('Baseline = a model that ignores every feature and always predicts the training mean rating (ratings) or the most common class (success). Tuned model = the final validation-selected version of each model (and hit threshold for success).')
        if task == 'success' and not baseline.empty:
            # Explain why the baseline scores well on Hit metrics: it labels every movie a Hit.
            success_frame = fitted_models['success'][2]
            training_movies = success_frame.loc[success_frame.release_date.lt(pd.Timestamp(success_meta['cutoff']))]
            training_hits = int(training_movies.success.eq(2).sum())
            base = baseline.iloc[0]
            st.caption(f"The baseline predicts Hit for every movie because Hit was the most common training class "
                       f"({training_hits:,} of {len(training_movies):,} movies). Its Hit recall of {base['Hit recall']:.3f} "
                       f"and Hit F1 of {base['Hit F1']:.3f} therefore come from labeling everything a Hit, and its "
                       f"Macro F1 of {base['Macro F1']:.3f} and Moderate recall of {base['Moderate recall']:.3f} "
                       f"show that it does not separate the three classes.")
        if task == 'rating':
            with st.expander('Linear model variants: OLS, Ridge, Lasso, Elastic Net'):
                st.write('One notebook compares four linear variants on identical chronological folds. The lowest validation MAE selects the family winner used above and in Movie Predictions.')
                version = st.selectbox('Linear comparison version', list(VARIANTS.values()),
                                       index=list(VARIANTS.values()).index('Validation-selected'), key='linear_version')
                members = in_cohort.loc[in_cohort.Version.eq('Linear variant · ' + version)]
                comparison_table(members, {'Validation MAE': 'Validation MAE ↓', 'MAE': 'Test MAE ↓',
                                           'RMSE': 'Test RMSE ↓', 'R2': 'Test R² ↑', 'Family winner': 'Selected variant'},
                                 f'Linear variants · {version}', 'rating-linear-variants',
                                 highlight_model=rating_meta['selected_variant'], highlight_label='Selected linear variant')
                st.caption('Family winner is selected from the final validation scores. Test scores do not choose it. Settings-only validation MAE is unavailable in the saved reports.')
        if not unavailable.empty:
            st.warning('Some models have unavailable results. They remain listed here.')
            st.dataframe(unavailable[['Model', 'Status']], hide_index=True, width='stretch')
        with st.expander(f'What do the {task} metrics mean?'):
            if task == 'rating':
                st.markdown('**MAE ↓:** average rating error in points. **RMSE ↓:** gives larger errors more weight. **R² ↑:** variation explained relative to the test-set mean, and it can be negative.')
            else:
                st.markdown('**Hit precision:** how often predicted hits are actual hits. **Recall:** how many actual hits are found. **F1:** balances precision and recall. **Accuracy:** fraction of all correct labels. **Macro F1:** equally averages all three class F1 scores. **Moderate recall:** fraction of actual moderate movies identified. **ROC AUC:** Hit vs rest ranking. **Multiclass ROC AUC:** macro average of three one-vs-rest rankings.')
                st.caption(f'The selection goal is ≥{SUCCESS_MIN_VALIDATION_PRECISION:.0%} mean validation hit precision, then highest hit F1. It does not guarantee {SUCCESS_MIN_VALIDATION_PRECISION:.0%} test precision. The hit threshold selects Hit when reached. Otherwise the larger Bust/Moderate probability wins. Inspect moderate recall and macro F1 alongside hit metrics.')
    with st.expander('Model inventory and result availability'):
        st.dataframe(statuses, hide_index=True, width='stretch')

with about_tab:
    st.subheader('Two questions. One movie project.')
    st.write('How accurately can movie characteristics and a director’s earlier film history predict viewer ratings and financial success?')
    a, b = st.columns(2)
    with a, st.container(border=True):
        st.markdown('#### Viewer ratings')
        st.write('Predict TMDB vote_average on a 0–10 scale. Rated movies remain eligible even without usable budgets or revenues.')
    with b, st.container(border=True):
        st.markdown('#### Financial success')
        st.write('Predict three categories: Bust (ratio ≤1), Moderate success (1<ratio<2.5), and Hit (ratio ≥2.5). The financial cohort requires reported budget ≥ $250,000 and revenue ≥ $1,000. Hit means revenue ≥ 2.5 × budget.')
    st.markdown('### Models used for predictions')
    st.write(f'Viewer rating: {rating_name}. Financial success: {success_name}.')
    st.write('The rating model uses earlier director history and five-year lead actor activity along with genres, runtime, release timing, log budget, certification, language and sequel status. The financial/success model keeps a smaller validation-selected set of runtime, log budget, the IMDb director count, certification, release month, language, sequel status and genres, so it does not use director, actor or company history.')
    st.write('Regularization controls the size of learned weights to help reduce overfitting. Lasso is the L1 penalty, and Ridge is the L2 penalty. Both penalties can be used with linear or logistic regression.')
    st.markdown('### Where the information comes from')
    st.write('TMDB supplies movie characteristics, ratings, budgets, revenues, cast and companies. IMDb supplies identities and earlier director film histories. An IMDb actor supplement improves some early five-year windows.')
    st.markdown('### From raw data to predictions')
    st.write('Collect → combine → clean → engineer earlier-film histories → chronological validation → evaluate later movies.')
    st.write('Features include genres, runtime, release timing, log budget, smoothed earlier director success and ratings, experience counts, five-year actor/company activity, and franchise history. Current ratings and financial success are outcomes, never predictor inputs.')
    st.write('Models use a November 18, 2017 cutoff: train before it and test on or after it. Three expanding validation folds stay within training. Imputation, encoding, scaling and PCA, where used, are fitted only on each training fold.')
    with st.expander('Limitations and interpretation', expanded=True):
        st.markdown('''- Unknown budgets remain missing in rating data and are imputed from training data. Missing financial outcomes are not busts.
- The sample favors sufficiently voted movies. Histories are incomplete and use retrospective snapshots.
- Earlier histories update through time: this is rolling evaluation, not one frozen forecast at the split date.
- Repeated test inspection makes findings exploratory. Model scores and hit likelihoods are not guarantees.
- PCA was tested with KNN. Clustering is not implemented in this layout.
- Predictions use saved regularized linear and logistic pipelines fitted only on earlier training movies. The demo includes later-test movies only, and financial predictions are unavailable outside the eligible financial cohort.''')
    st.caption('DS 6021 · Group 2 · AI-assisted app layout. Implementation and verification notes are in app/README.md.')
