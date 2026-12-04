from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

from machine_learning import preprocess_features_with_variance_filter, random_seed


def permutation_p_values(values, n_first=None):
    """Test a vector of paired differences or a difference between independent group means."""
    n = len(values)
    rng = np.random.default_rng(random_seed)
    limit = 4096
    simulations = 9999
    if n_first is None:
        observed = values.mean(axis=0)
        exact = n <= 12
        weights = (np.array(list(product([-1, 1], repeat=n))) if exact
                   else rng.choice([-1, 1], size=(simulations, n)))
        shuffled = weights @ values / n
    else:
        n_second = n - n_first
        observed = values[n_first:].mean(axis=0) - values[:n_first].mean(axis=0)
        total = comb(n, n_first)
        exact = total <= limit
        partitions = (combinations(range(n), n_first) if exact
                      else (rng.choice(n, size=n_first, replace=False) for _ in range(simulations)))
        shuffled_means = np.array([values[list(indices)].mean(axis=0) for indices in partitions])
        shuffled = (values.sum(axis=0) - shuffled_means * n_first) / n_second - shuffled_means

    # Use unsigned contrasts for two-sided PC tests and the norm for the joint test.
    reference = np.r_[np.abs(observed), np.linalg.norm(observed)]
    null = np.column_stack((np.abs(shuffled), np.linalg.norm(shuffled, axis=1)))
    tolerance = 1e-12 * np.maximum(reference, 1)
    exceedances = np.count_nonzero(null >= reference - tolerance, axis=0)
    correction = int(not exact)
    p_values = (exceedances + correction) / (len(null) + correction)
    return observed, p_values, 'Exact' if exact else 'Monte Carlo'


def replicate_tests(medians, axes):
    joint, individual, paired_differences = [], [], []
    by_rep = medians.set_index(['Category', 'Replicate'])
    for first, second in combinations(sorted(medians['Category'].unique()), 2):
        first_scores = by_rep.loc[first, axes]
        second_scores = by_rep.loc[second, axes]
        common = first_scores.index.intersection(second_scores.index)
        comparison = {
            'First category': first, 'Second category': second, 'Paired replicates': len(common),
            'Replicates in first category': len(first_scores),
            'Replicates in second category': len(second_scores),
        }
        if len(common):
            differences = second_scores.loc[common] - first_scores.loc[common]
            for rep, values in differences.iterrows():
                paired_differences.append({**comparison, 'Replicate': rep, **values.to_dict()})
            if len(common) < 2:
                joint.append({**comparison, 'Test': 'Skipped: fewer than two paired replicates'})
                continue
            effect, p, method = permutation_p_values(differences.to_numpy())
            test = f'{method} paired sign-flip'
        elif min(len(first_scores), len(second_scores)) >= 2:
            values = pd.concat([first_scores, second_scores]).to_numpy()
            effect, p, method = permutation_p_values(values, n_first=len(first_scores))
            test = f'{method} independent replicate permutation'
        else:
            joint.append({**comparison, 'Test': 'Skipped: fewer than two replicates in a category'})
            continue

        joint.append({**comparison, 'Test': test, 'Shift magnitude': np.linalg.norm(effect), 'P value': p[-1]})
        for axis, shift, axis_p in zip(axes, effect, p[:-1]):
            individual.append({**comparison, 'PC': axis, 'Mean shift (second minus first)': shift,
                               'Test': test, 'P value': axis_p})

    joint = pd.DataFrame(joint)
    individual = pd.DataFrame(individual)
    for results in (joint, individual):
        if 'P value' in results:
            tested = results['P value'].notna()
            results.loc[tested, 'Holm-adjusted P value'] = multipletests(results.loc[tested, 'P value'],
                                                                       method='holm')[1]
    return joint, individual, pd.DataFrame(paired_differences)


def plot_pca_superplots(scores, medians, axes, color_map, filename):
    categories = sorted(scores['Category'].unique())
    positions = {cat: i for i, cat in enumerate(categories)}
    rows = (len(axes) + 1) // 2
    row_gap = 62
    height = rows * 270 + (rows - 1) * row_gap
    fig = make_subplots(rows=rows, cols=min(2, len(axes)), subplot_titles=axes,
                        vertical_spacing=row_gap / height)
    rng = np.random.default_rng(random_seed)
    for rep, tracks in scores.groupby('Replicate', sort=True):
        centers = medians[medians['Replicate'].eq(rep)].sort_values('Category')
        x = tracks['Category'].map(positions).to_numpy() + rng.uniform(-0.18, 0.18, len(tracks))
        median_x = centers['Category'].map(positions)
        style = dict(legendgroup=rep, name=rep)
        marker = dict(color=color_map[rep], size=4, opacity=0.38)
        for i, axis in enumerate(axes):
            row, col = i // 2 + 1, i % 2 + 1
            fig.add_trace(go.Scattergl(x=x, y=tracks[axis], mode='markers', marker=marker, **style,
                                       text=tracks['Object ID'].astype(str), showlegend=False,
                                       hovertemplate='Object ID: %{text}<br>Score: %{y:.3g}<extra>%{fullData.name}</extra>'),
                          row=row, col=col)
            fig.add_trace(go.Scattergl(x=median_x, y=centers[axis], mode='markers+lines' if len(centers) > 1 else 'markers',
                                       marker=dict(color=color_map[rep], size=10, symbol='diamond'),
                                       line=dict(color=color_map[rep], width=1), showlegend=i == 0, **style,
                                       hovertemplate='Replicate median: %{y:.3g}<extra>%{fullData.name}</extra>'),
                          row=row, col=col)
    fig.update_xaxes(tickmode='array', tickvals=list(positions.values()), ticktext=categories,
                     range=[-0.5, len(categories) - 0.5])
    fig.update_layout(title='Pooled PCA SuperPlots', height=height + 150, template='plotly_white',
                      legend_title_text='Replicate')
    fig.write_html(filename)


def write_replicate_pca(data, features, color_map, excel_output, html_output, *, correlation_threshold):
    data = data.assign(Category=data['Category'].astype('string'))
    # Omit features unavailable in an entire replicate so a workbook from an older
    # run does not silently disappear from the pooled fit.
    coverage = data.groupby('Replicate')[features].count()
    common_features = [feature for feature in features if (coverage[feature] > 0).all()]
    inputs = data.dropna(subset=['Category'])
    processed = pd.DataFrame()
    mapping = {}
    if common_features:
        processed, _, mapping, _ = preprocess_features_with_variance_filter(
            inputs[['Object ID', 'Category', *common_features]], analysis_type='Pooled replicate PCA',
            correlation_threshold=correlation_threshold,
        )

    notes = [
        ('Scope', 'One PCA fit on pooled object tracks using common summary features. Category and replicate are excluded from fitting.'),
        ('Fit weighting', 'Each eligible track contributes to the fit. Each biological replicate contributes one median per category to the tests.'),
        ('PC selection', 'Retain PCs to 95% cumulative explained variance, with at least two when rank allows.'),
        ('Groups in the same replicates', 'Use paired differences from shared replicates only. Sign flips assume these differences are exchangeable under reversal under the null.'),
        ('Groups in distinct replicates', 'Use independent replicate permutations when there are no shared replicates. Requires independent, exchangeable replicates.'),
        ('Effects', 'Mean score difference (second minus first). The joint statistic is the Euclidean length of this vector in PCA score units.'),
        ('Multiplicity', 'Holm correction across joint comparisons, and separately across all PC-by-comparison tests.'),
        ('Design', 'Each input workbook should represent one independent biological replicate. Use matching acquisition/analysis settings; interpretations are descriptive where the design does not support the tests.'),
    ]
    feature_info = pd.DataFrame({'Input feature': features})
    model_feature = {original: retained for retained, group in mapping.items() for original in group}
    feature_info['Used as'] = feature_info['Input feature'].map(model_feature)
    feature_info['Status'] = [
        'Used' if feature in model_feature else 'Unavailable in one or more replicates' if feature not in common_features
        else 'Removed during preprocessing' for feature in features
    ]
    counts = data.groupby(['Replicate', 'Category'], dropna=False).size().rename('Input tracks').to_frame()
    used = inputs.loc[processed.index, ['Replicate', 'Category']].groupby(['Replicate', 'Category']).size()
    counts['Tracks in PCA'] = used.reindex(counts.index, fill_value=0)
    if len(processed) < 2 or not (processed.var(ddof=0) > np.finfo(float).eps).any():
        notes.append(('Result', 'Pooled PCA skipped: fewer than two usable tracks or no varying common features.'))
        with pd.ExcelWriter(excel_output, engine='openpyxl', mode='a') as writer:
            pd.DataFrame(notes, columns=['Setting', 'Details']).to_excel(writer, sheet_name='PCA Notes', index=False)
            counts.reset_index().to_excel(writer, sheet_name='PCA Track Counts', index=False)
            feature_info.to_excel(writer, sheet_name='PCA Input Features', index=False)
        return

    model = PCA()
    values = model.fit_transform(processed)
    cumulative = model.explained_variance_ratio_.cumsum()
    rank = np.count_nonzero(model.explained_variance_ratio_ > np.finfo(float).eps)
    n_components = min(rank, max(2, np.searchsorted(cumulative, 0.95) + 1))
    axes = [f'PC{i + 1}' for i in range(n_components)]
    scores = inputs.loc[processed.index, ['Replicate', 'Category', 'Object ID']].reset_index(drop=True)
    scores[axes] = values[:, :n_components]
    medians = scores.groupby(['Replicate', 'Category'])[axes].median().reset_index()
    joint, individual, differences = replicate_tests(medians, axes)
    loadings = pd.DataFrame(model.components_[:n_components].T, index=processed.columns, columns=axes)
    variance = pd.DataFrame({'Component': axes, 'Explained variance': model.explained_variance_ratio_[:n_components],
                             'Cumulative explained variance': cumulative[:n_components]})
    with pd.ExcelWriter(excel_output, engine='openpyxl', mode='a') as writer:
        for sheet, frame in [
            ('PCA Notes', pd.DataFrame(notes, columns=['Setting', 'Details'])),
            ('PCA Track Counts', counts.reset_index()), ('PCA Input Features', feature_info),
            ('PCA Scores', scores), ('PCA Replicate Medians', medians), ('PCA Explained Variance', variance),
            ('PCA Joint Tests', joint), ('PCA Component Tests', individual), ('PCA Paired Differences', differences),
        ]:
            frame.to_excel(writer, sheet_name=sheet, index=False)
        loadings.to_excel(writer, sheet_name='PCA Loadings', index_label='Feature')
    plot_pca_superplots(scores, medians, axes, color_map, html_output)
