import itertools
import logging
import warnings
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import KFold, train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, LabelEncoder
import scikit_posthocs as sp
from scipy import stats
import time
import xgboost.sklearn as xgb
from xgboost import XGBClassifier

from msd_parallel import TRACK_MSD_SLOPE
from shared_state import messages, thread_lock, complete_progress_step


class XGBAbortException(Exception):
    pass


min_required_group_test = 5     # Minimum number of samples per tested category
min_required_xgb = 10           # Minimum number of samples for XGBoost
min_required_train_test = 20    # Minimum for using Train-Test Split method in XGBoost
test_size = 0.4                 # Proportion of data to use for testing when using Train-Test Split method in XGBoost
variance_threshold = 0.01       # Threshold for near-zero variance feature removal
correlation_threshold = 0.95    # Pearson correlation threshold. Features with correlation above this threshold will be grouped together.
random_seed = 42                # Random seed for reproducibility


def safe_ml_operation(operation_func, error_step=None, *args, **kwargs):
    try:
        return operation_func(*args, **kwargs)
    except XGBAbortException:
        raise
    except Exception as error:
        logging.exception("%s analysis failed", operation_func.__name__)
        with thread_lock:
            messages.append(f"{error_step or operation_func.__name__} analysis failed: {error}")
        if error_step:
            complete_progress_step(error_step)


def remove_near_zero_variance(df, threshold=None):
    if threshold is None:
        threshold = variance_threshold
    selector = VarianceThreshold(threshold=threshold)
    try:
        feature_mask = selector.fit(df).get_support()
    except ValueError:
        if not hasattr(selector, 'variances_') or (selector.variances_ > threshold).any():
            raise
        feature_mask = np.zeros(df.shape[1], dtype=bool)
    removed_features = df.columns[~feature_mask].tolist()
    df_filtered = df.loc[:, feature_mask]

    return df_filtered, removed_features


def apply_category_filter(df, cat_filter):
    if cat_filter is None:
        return df
    if pd.api.types.is_numeric_dtype(df['Category']):
        try:
            filter_vals = pd.to_numeric(cat_filter)
        except ValueError:
            filter_vals = cat_filter
    else:
        filter_vals = [str(x) for x in cat_filter]
    filtered_df = df[df['Category'].isin(filter_vals)]
    if filtered_df.empty:
        with thread_lock:
            messages.append('No data available for the selected categories.')

    return filtered_df


def detect_correlated_features(df, threshold):
    corr_matrix = df.corr().abs()
    corr_array = corr_matrix.to_numpy().copy()
    np.fill_diagonal(corr_array, 0)
    corr_matrix = pd.DataFrame(corr_array, index=corr_matrix.index, columns=corr_matrix.columns)
    pairs = [
        (i, j, corr_matrix.loc[i, j])
        for i in corr_matrix.columns
        for j in corr_matrix.columns
        if i < j and corr_matrix.loc[i, j] >= threshold
    ]
    pairs.sort(key=lambda x: -x[2])

    assigned = set()
    groups = []
    for i, j, corr in pairs:
        if i not in assigned and j not in assigned:
            groups.append({i, j})
            assigned.update([i, j])
        elif i not in assigned:
            for group in groups:
                if j in group:
                    group.add(i)
                    assigned.add(i)
                    break
        elif j not in assigned:
            for group in groups:
                if i in group:
                    group.add(j)
                    assigned.add(j)
                    break

    for col in df.columns:
        if col not in assigned:
            groups.append({col})

    groups = [sorted(list(g)) for g in groups]
    return groups


def aggregate_correlated_features(df, feature_groups):
    aggregated_data = []
    feature_mapping = {}
    for i, group in enumerate(feature_groups):
        group_features_label = ", ".join(group)
        aggregated_data.append(df[list(group)].mean(axis=1))
        feature_mapping[group_features_label] = list(group)
    aggregated_df = pd.DataFrame(aggregated_data).T
    aggregated_df.columns = [", ".join(group) for group in feature_groups]

    return aggregated_df, feature_mapping


def create_correlation_sheet(df, feature_groups, threshold, writer):
    corr_matrix = df.corr().abs()

    corr_array = corr_matrix.to_numpy().copy()
    np.fill_diagonal(corr_array, 0)

    corr_matrix = pd.DataFrame(
        corr_array,
        index=corr_matrix.index,
        columns=corr_matrix.columns
    )

    feature_to_group = {}
    for i, group in enumerate(feature_groups):
        for feature in group:
            feature_to_group[feature] = i if len(group) > 1 else None

    correlation_decisions = []
    for i in corr_matrix.columns:
        for j in corr_matrix.columns:
            if i < j:
                corr_value = corr_matrix.loc[i, j]
                same_group = feature_to_group[i] == feature_to_group[j]
                meets_threshold = corr_value >= threshold
                correlation_decisions.append({
                    'Feature_1': i,
                    'Feature_2': j,
                    'Correlation': corr_value,
                    'Meets_Threshold': meets_threshold,
                    'Actually_Grouped': same_group,
                    'Aggregated_Feature_1': (
                        feature_to_group[i]
                        if feature_to_group[i] is not None else ''
                    ),
                    'Aggregated_Feature_2': (
                        feature_to_group[j]
                        if feature_to_group[j] is not None else ''
                    )
                })

    correlations_df = pd.DataFrame(correlation_decisions)
    correlations_df = correlations_df.sort_values(
        'Correlation',
        ascending=False
    )
    correlations_df.to_excel(
        writer,
        sheet_name='Feature Correlations',
        index=False
    )


def create_aggregation_sheet(df, feature_groups, aggregated_df, writer):
    for i, group in enumerate(feature_groups):
        if len(group) > 1:
            original_data = df[group]
            group_name = ", ".join(group)
            aggregated_data = aggregated_df[[group_name]]
            aggregated_data.columns = ['Aggregated_Mean']
            comparison_df = pd.concat([original_data, aggregated_data], axis=1)
            sheet_name = f'Aggregated Feature {i}'
            comparison_df.to_excel(writer, sheet_name=sheet_name, index=False)


def log_transform_features(features):
    return np.sign(features) * np.log(np.abs(features) + 1)


def scale_features(features, scaler):
    scaled = scaler.transform(features)
    return pd.DataFrame(scaled, columns=features.columns, index=features.index)


def fill_missing_msd_slope(train, test=None):
    if TRACK_MSD_SLOPE not in train:
        return train, test

    observed_slopes = train[TRACK_MSD_SLOPE].dropna()
    if observed_slopes.empty:
        train = train.drop(columns=TRACK_MSD_SLOPE)
        if test is not None:
            test = test.drop(columns=TRACK_MSD_SLOPE)
    else:
        median = observed_slopes.median()
        train = train.fillna({TRACK_MSD_SLOPE: median})
        if test is not None:
            test = test.fillna({TRACK_MSD_SLOPE: median})
    return train, test


def preprocess_features_with_variance_filter(df, writer=None, analysis_type=""):
    df_features = df.drop(['Object ID', 'Category'], axis=1)
    categories = df['Category']
    object_ids = df['Object ID']

    if writer is not None:
        df.to_excel(writer, sheet_name='1. Filter Categories', index=False)

    zero_check_columns = ['Mean Velocity', 'Median Velocity']
    available_zero_check_columns = [col for col in zero_check_columns if col in df_features.columns]

    if available_zero_check_columns:
        zero_mask = (df_features[available_zero_check_columns] == 0).any(axis=1)
        df_features = df_features[~zero_mask]
        categories = categories[~zero_mask]
        object_ids = object_ids[~zero_mask]

    if writer is not None:
        df_after_zero_filter = df_features.copy()
        df_after_zero_filter.insert(0, 'Object ID', object_ids)
        df_after_zero_filter.insert(1, 'Category', categories)
        df_after_zero_filter.to_excel(writer, sheet_name='2. Remove Non-Moving Objs.', index=False)

    log_data = log_transform_features(df_features)
    log_data = log_data.replace([np.inf, -np.inf], np.nan)
    required_features = log_data.columns.drop(TRACK_MSD_SLOPE, errors='ignore')
    log_data, _ = fill_missing_msd_slope(log_data.dropna(subset=required_features))
    categories = categories.loc[log_data.index]
    object_ids = object_ids.loc[log_data.index]

    if log_data.empty:
        with thread_lock:
            messages.append(
                f"No valid samples remain after {analysis_type} preprocessing. "
                f"{analysis_type} will be skipped."
            )
            messages.append('')

        return log_data, categories, {}, []

    scaled_df = scale_features(log_data, StandardScaler().fit(log_data))

    if writer is not None:
        scaled_data_with_ids = scaled_df.copy()
        scaled_data_with_ids.insert(0, 'Object ID', object_ids)
        scaled_data_with_ids.insert(1, 'Category', categories)
        scaled_data_with_ids.to_excel(writer, sheet_name='3. Transform & Scale', index=False)

    scaled_df_filtered, removed_features = remove_near_zero_variance(scaled_df, variance_threshold)

    def format_feature_list(features, max_display=5):
        if len(features) <= max_display:
            return ', '.join(features)
        return f"{', '.join(features[:max_display])}... ({len(features)} total)"

    if removed_features:
        with thread_lock:
            messages.append(
                f"Removed {len(removed_features)} near-zero variance feature(s) from {analysis_type}: {format_feature_list(removed_features)}")
            messages.append('')

    if scaled_df_filtered.empty:
        return scaled_df_filtered, categories, {}, removed_features

    feature_groups = detect_correlated_features(scaled_df_filtered, threshold=correlation_threshold)
    aggregated_features, feature_mapping = aggregate_correlated_features(scaled_df_filtered, feature_groups)

    if writer is not None:
        processed_data = aggregated_features.copy()
        processed_data.insert(0, 'Object ID', object_ids)
        processed_data.insert(1, 'Category', categories)
        processed_data.to_excel(writer, sheet_name='4. Aggregate Corr. Features', index=False)

        create_correlation_sheet(scaled_df_filtered, feature_groups, correlation_threshold, writer)
        create_aggregation_sheet(scaled_df_filtered, feature_groups, aggregated_features, writer)

    return aggregated_features, categories, feature_mapping, removed_features


def prepare_data_for_training(features, categories, use_kfold=False):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(categories)

    if use_kfold:
        return features, None, y_encoded, None, label_encoder, True
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            features, y_encoded, test_size=test_size, random_state=random_seed, stratify=y_encoded
        )
        return x_train, x_test, y_train, y_test, label_encoder, False


def prepare_data_for_analysis(df_selected, min_samples, analysis_type=""):
    class_counts = df_selected['Category'].value_counts()
    to_drop = class_counts[class_counts < min_samples].index.tolist()
    df_filtered = df_selected[~df_selected['Category'].isin(to_drop)]

    if df_filtered.empty:
        return None, None, None

    categories = df_filtered['Category']
    features = df_filtered.drop(['Object ID', 'Category'], axis=1)
    return df_filtered, categories, features


def adaptive_hyperparameter_grid(total_samples, is_pairwise=False):
    if is_pairwise:
        if total_samples < 50:
            return {
                'n_estimators': [50, 100],
                'learning_rate': [0.1, 0.2],
                'max_depth': [3, 4],
                'gamma': [0.0, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'min_child_weight': [1, 3],
                'reg_alpha': [0.0, 0.1],
                'reg_lambda': [0.0, 0.1]
            }
        else:
            return {
                'n_estimators': [100, 200],
                'learning_rate': [0.05, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'gamma': [0.0, 0.1],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'min_child_weight': [1, 3],
                'reg_alpha': [0.0, 0.1],
                'reg_lambda': [0.0, 0.1]
            }

    if total_samples < 50:
        return {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.05, 0.1, 0.2],
            'max_depth': [2, 3, 4],
            'gamma': [0.0, 0.1],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'min_child_weight': [1, 3],
            'reg_alpha': [0.0, 0.1],
            'reg_lambda': [0.0, 0.1]
        }
    else:
        return {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2, 0.3],
            'max_depth': [3, 5, 7, 9],
            'gamma': [0.0, 0.05, 0.1, 0.2],
            'subsample': [0.6, 0.8, 1.0],
            'colsample_bytree': [0.6, 0.8, 1.0],
            'min_child_weight': [1, 3, 5],
            'reg_alpha': [0.0, 0.1, 0.5],
            'reg_lambda': [0.0, 0.1, 0.5]
        }


def optimize_hyperparameters_adaptive(x_train, y_train, use_kfold=False, is_pairwise=False):
    total_samples = len(x_train)
    _, class_sizes = np.unique(y_train, return_counts=True)
    if len(class_sizes) >= 2 and class_sizes.min() >= 2:
        cv_folds = min(5 if use_kfold else 3, int(class_sizes.min()))
        cv_strategy = cv_folds
        if use_kfold:
            cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)

        model = xgb.XGBClassifier(
            objective='multi:softmax',
            eval_metric='mlogloss',
            num_class=len(class_sizes),
            n_jobs=-1
        )
        n_iter = 25 if is_pairwise and total_samples < 50 else (50 if total_samples < 50 else 100)
        if is_pairwise and total_samples >= 50:
            n_iter = 50

        random_search = RandomizedSearchCV(
            estimator=model,
            param_distributions=adaptive_hyperparameter_grid(total_samples, is_pairwise),
            n_iter=n_iter,
            cv=cv_strategy,
            scoring='accuracy',
            n_jobs=-1,
            random_state=random_seed,
        )
        try:
            random_search.fit(x_train, y_train)
            return random_search.best_params_
        except Exception:
            pass

    return {
        'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3 if total_samples < 50 else 5,
        'gamma': 0.0, 'subsample': 1.0, 'colsample_bytree': 1.0,
        'min_child_weight': 1, 'reg_alpha': 0.0, 'reg_lambda': 0.0
    }


def train_and_evaluate(x_train, y_train, x_test, y_test, params):
    model = xgb.XGBClassifier(
        objective='multi:softmax',
        eval_metric='mlogloss',
        num_class=len(np.unique(y_train)),
        n_jobs=-1,
        **params
    )
    eval_set = [(x_train, y_train), (x_test, y_test)]
    model.fit(x_train, y_train, eval_set=eval_set, verbose=False)
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy, model


def decode_classification_report_labels(report_df, label_encoder):
    label_mapping = dict(enumerate(label_encoder.classes_))

    summary_rows = ['accuracy', 'macro avg', 'weighted avg']
    filtered_report = report_df[~report_df.index.isin(summary_rows)]

    new_index = []
    for idx_val in filtered_report.index:
        try:
            encoded_label = int(idx_val)
            new_index.append(str(label_mapping.get(encoded_label, idx_val)))
        except ValueError:
            new_index.append(str(idx_val))

    cleaned_report = filtered_report.copy()
    cleaned_report.index = new_index

    return cleaned_report


def xgb_output(writer, results_data):
    if 'Full Dataset' in results_data:
        full_data = results_data['Full Dataset']
        full_features = full_data['features']
        full_report = full_data['report']

        features_only = full_features[full_features['Feature'] != ''].copy()
        features_only = features_only[~features_only['Feature'].isin(['Categories:', 'Method:'])].copy()
        features_only.to_excel(writer, sheet_name='Full Dataset Features', index=False)

        report_only = full_report[full_report.index != ''].copy()
        classification_rows = report_only[~report_only.index.isin(['Accuracy:', 'Method:'])].copy()

        classification_rows.reset_index(inplace=True)
        classification_rows.columns = ['Category', 'Precision', 'Recall', 'F1 Score', 'Support']

        accuracy_value = full_data['accuracy']
        method_value = full_data['method']

        blank_row = pd.DataFrame([['', '', '', '', '']], columns=['Category', 'Precision', 'Recall', 'F1 Score', 'Support'])
        accuracy_info = pd.DataFrame([
            ['Accuracy:', f'{accuracy_value:.3f}', '', '', ''],
            ['Method:', method_value, '', '', '']
        ], columns=['Category', 'Precision', 'Recall', 'F1 Score', 'Support'])

        full_report_final = pd.concat([classification_rows, blank_row, accuracy_info], ignore_index=True)
        full_report_final.to_excel(writer, sheet_name='Full Dataset Report', index=False)

    pairwise_features = []
    pairwise_reports = []

    for comparison, data in results_data.items():
        if comparison != 'Full Dataset' and 'vs' in comparison:
            cat1, cat2 = comparison.split(' vs ')

            features_df = data['features'].copy()
            features_df = features_df[features_df['Feature'] != ''].copy()
            features_df = features_df[~features_df['Feature'].isin(['Categories:', 'Method:'])].copy()
            features_df.insert(0, 'Comparator 1', cat1)
            features_df.insert(1, 'Comparator 2', cat2)
            pairwise_features.append(features_df)

            report_df = data['report'].copy()
            report_df = report_df[report_df.index != ''].copy()
            classification_rows_pair = report_df[~report_df.index.isin(['Accuracy:', 'Method:'])].copy()

            classification_rows_pair.reset_index(inplace=True)
            classification_rows_pair.columns = ['Category', 'Precision', 'Recall', 'F1 Score', 'Support']

            accuracy_value_pair = data['accuracy']
            method_value_pair = data['method']

            blank_row_pair = pd.DataFrame([['', '', '', '', '']], columns=['Category', 'Precision', 'Recall', 'F1 Score', 'Support'])
            accuracy_info_pair = pd.DataFrame([
                ['Accuracy:', f'{accuracy_value_pair:.3f}', '', '', ''],
                ['Method:', method_value_pair, '', '', '']
            ], columns=['Category', 'Precision', 'Recall', 'F1 Score', 'Support'])

            report_df_final = pd.concat([classification_rows_pair, blank_row_pair, accuracy_info_pair], ignore_index=True)
            report_df_final.insert(0, 'Comparator 1', cat1)
            report_df_final.insert(1, 'Comparator 2', cat2)
            pairwise_reports.append(report_df_final)

    if pairwise_features:
        all_pairwise_features = pd.concat(pairwise_features, ignore_index=True)
        all_pairwise_reports = pd.concat(pairwise_reports, ignore_index=True)

        all_pairwise_features.to_excel(writer, sheet_name='Pairwise Features', index=False)
        all_pairwise_reports.to_excel(writer, sheet_name='Pairwise Reports', index=False)

        workbook = writer.book
        border_format = workbook.add_format({'top': 1})

        if 'Pairwise Features' in writer.sheets:
            worksheet_features = writer.sheets['Pairwise Features']
            worksheet_features.conditional_format(1, 0, 1, len(all_pairwise_features.columns)-1,
                                                {'type': 'no_errors', 'format': border_format})

            current_comparison = None
            for idx, row in all_pairwise_features.iterrows():
                comparison_key = f"{row['Comparator 1']} vs {row['Comparator 2']}"
                if current_comparison is not None and current_comparison != comparison_key:
                    worksheet_features.conditional_format(idx+1, 0, idx+1, len(all_pairwise_features.columns)-1,
                                                        {'type': 'no_errors', 'format': border_format})
                current_comparison = comparison_key

        if 'Pairwise Reports' in writer.sheets:
            worksheet_reports = writer.sheets['Pairwise Reports']
            worksheet_reports.conditional_format(1, 0, 1, len(all_pairwise_reports.columns)-1,
                                               {'type': 'no_errors', 'format': border_format})

            current_comparison = None
            for idx, row in all_pairwise_reports.iterrows():
                comparison_key = f"{row['Comparator 1']} vs {row['Comparator 2']}"
                if current_comparison is not None and current_comparison != comparison_key:
                    worksheet_reports.conditional_format(idx+1, 0, idx+1, len(all_pairwise_reports.columns)-1,
                                                       {'type': 'no_errors', 'format': border_format})
                current_comparison = comparison_key

    try:
        all_keys = set()
        for run_name, data in results_data.items():
            hp = data.get('hyperparams', {})
            if isinstance(hp, dict):
                all_keys.update(hp.keys())
        if all_keys:
            columns = ['Run', 'Method'] + sorted(all_keys)
            rows = []
            for run_name, data in results_data.items():
                hp = data.get('hyperparams', {})
                row = {'Run': run_name, 'Method': data.get('method', '')}
                for k in all_keys:
                    row[k] = hp.get(k, '')
                rows.append(row)
            df_hparams = pd.DataFrame(rows, columns=columns)
            df_hparams.to_excel(writer, sheet_name='Optimized Hyperparams', index=False)
    except Exception:
        pass


def xgboost(df_selected, output_file, features, categories, suffix="", use_umap=False):
    save_xgb = output_file + f'_XGB{suffix}.xlsx'
    results_data = {}

    category_counts = categories.value_counts()
    singletons = category_counts[category_counts == 1].index
    if len(singletons):
        categories = categories[~categories.isin(singletons)]
        features = features.loc[categories.index]
        with thread_lock:
            messages.append(f"XGBoost{suffix} excluded categories with one usable track: "
                            + ", ".join(map(str, singletons)))
    category_counts = category_counts[category_counts >= 2]
    if len(category_counts) < 2:
        return
    use_kfold = not use_umap and category_counts.min() < min_required_xgb

    x_train, x_test, y_train, y_test, label_encoder, is_kfold = prepare_data_for_training(
        features, categories, use_kfold=use_kfold)

    if use_umap:
        x_train, x_test = fit_umap_split(x_train, x_test)
    best_params = optimize_hyperparameters_adaptive(x_train, y_train, is_kfold)

    if not is_kfold:
        _, model = train_and_evaluate(x_train, y_train, x_test, y_test, best_params)
        y_pred = model.predict(x_test)
    else:
        model = xgb.XGBClassifier(
            objective='multi:softmax',
            eval_metric='mlogloss',
            num_class=len(np.unique(y_train)),
            n_jobs=-1,
            **best_params
        )
        model.fit(x_train, y_train)

        y_pred_full = model.predict(x_train)
        y_test = y_train
        y_pred = y_pred_full

    feature_importance = pd.DataFrame({
        'Feature': x_train.columns.tolist(),
        'Importance': model.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    blank_row = pd.DataFrame({'Feature': [''], 'Importance': ['']})
    comparison_info = pd.DataFrame({
        'Feature': ['Categories:', 'Method:'],
        'Importance': [f'Full Dataset', 'K-fold CV' if is_kfold else 'Train-Test Split']
    })

    feature_importance_with_info = pd.concat([
        feature_importance,
        blank_row,
        comparison_info
    ], ignore_index=True)

    if y_test is not None and y_pred is not None:
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).transpose()
        accuracy_value = report_df.loc['accuracy', 'precision']
        report_df = decode_classification_report_labels(report_df, label_encoder)

        blank_row_report = pd.DataFrame({
            'precision': [''], 'recall': [''], 'f1-score': [''], 'support': ['']
        }, index=[''])

        accuracy_info = pd.DataFrame({
            'precision': ['Accuracy:', 'Method:'],
            'recall': [f'{accuracy_value:.3f}', 'K-fold CV' if is_kfold else 'Train-Test Split'],
            'f1-score': ['', ''],
            'support': ['', '']
        }, index=['', ''])

        report_with_info = pd.concat([report_df, blank_row_report, accuracy_info])
    else:
        report_with_info = pd.DataFrame()
        accuracy_value = 0

    results_data['Full Dataset'] = {
        'features': feature_importance_with_info,
        'report': report_with_info,
        'accuracy': accuracy_value,
        'method': 'K-fold CV' if is_kfold else 'Train-Test Split',
        'hyperparams': best_params,
    }

    aligned_df_selected = df_selected.loc[features.index]
    aligned_df_selected = aligned_df_selected.copy()
    aligned_df_selected['Category'] = categories.loc[features.index]

    unique_categories = aligned_df_selected['Category'].nunique()

    if unique_categories > 2:
        labels = aligned_df_selected['Category']
        unique_cats = aligned_df_selected['Category'].unique()
        category_pairs = list(itertools.combinations(unique_cats, 2))

        param_cache = {}

        for comparison_num, (cat1, cat2) in enumerate(category_pairs, 1):
            try:
                pair_mask = labels.isin([cat1, cat2])
                pair_indices = labels[pair_mask].index

                pair_data = features.loc[pair_indices]
                pair_labels = labels.loc[pair_indices]

                if pair_data.empty or pair_labels.empty:
                    continue

                pair_category_counts = category_counts.loc[[cat1, cat2]]
                pair_min_count = int(pair_category_counts.min())
                pair_use_kfold = not use_umap and pair_min_count < min_required_xgb
                total_pair_samples = len(pair_labels)

                cache_key = f"{pair_use_kfold}_{total_pair_samples//10*10}"

                if pair_use_kfold:
                    label_encoder_pair = LabelEncoder()
                    y_encoded = label_encoder_pair.fit_transform(pair_labels)

                    if cache_key in param_cache:
                        best_params_pair = param_cache[cache_key]
                    else:
                        best_params_pair = optimize_hyperparameters_adaptive(pair_data, y_encoded, pair_use_kfold, is_pairwise=True)
                        param_cache[cache_key] = best_params_pair

                    model_pair = XGBClassifier(
                        objective='multi:softmax',
                        eval_metric='mlogloss',
                        num_class=len(np.unique(y_encoded)),
                        n_jobs=-1,
                        **best_params_pair
                    )

                    cv_folds = min(pair_min_count, max(2, min(3, len(pair_labels) // 4)))
                    cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_seed)

                    y_true_all = []
                    y_pred_all = []

                    for train_idx, test_idx in cv_strategy.split(pair_data, y_encoded):
                        try:
                            x_train_cv, x_test_cv = pair_data.iloc[train_idx], pair_data.iloc[test_idx]
                            y_train_cv, y_test_cv = y_encoded[train_idx], y_encoded[test_idx]

                            model_pair.fit(x_train_cv, y_train_cv)
                            y_pred_cv = model_pair.predict(x_test_cv)

                            if len(y_test_cv) == len(y_pred_cv):
                                y_true_all.extend(y_test_cv)
                                y_pred_all.extend(y_pred_cv)
                        except Exception:
                            continue

                    model_pair.fit(pair_data, y_encoded)

                else:
                    x_train_pair, x_test_pair, y_train_pair, y_test_pair, label_encoder_pair, _ = prepare_data_for_training(
                        pair_data, pair_labels, use_kfold=pair_use_kfold)

                    if use_umap:
                        x_train_pair, x_test_pair = fit_umap_split(x_train_pair, x_test_pair)
                    if cache_key in param_cache:
                        best_params_pair = param_cache[cache_key]
                    else:
                        best_params_pair = optimize_hyperparameters_adaptive(x_train_pair, y_train_pair, False, is_pairwise=True)
                        param_cache[cache_key] = best_params_pair

                    model_pair = XGBClassifier(
                        objective='multi:softmax',
                        eval_metric='mlogloss',
                        num_class=len(np.unique(y_train_pair)),
                        n_jobs=-1,
                        **best_params_pair
                    )

                    model_pair.fit(x_train_pair, y_train_pair)

                    y_true_all = y_test_pair
                    y_pred_all = model_pair.predict(x_test_pair)
                    pair_data = x_train_pair

                feature_importance_pair = pd.DataFrame({
                    'Feature': pair_data.columns.tolist(),
                    'Importance': model_pair.feature_importances_
                }).sort_values(by='Importance', ascending=False)

                blank_row_pair = pd.DataFrame({'Feature': [''], 'Importance': ['']})
                comparison_info_pair = pd.DataFrame({
                    'Feature': ['Categories:', 'Method:'],
                    'Importance': [f'{cat1} vs {cat2}', 'K-fold CV' if pair_use_kfold else 'Train-Test Split']
                })

                feature_importance_with_info_pair = pd.concat([
                    feature_importance_pair,
                    blank_row_pair,
                    comparison_info_pair
                ], ignore_index=True)

                report_pair = classification_report(y_true_all, y_pred_all, output_dict=True, zero_division=0)
                report_df_pair = pd.DataFrame(report_pair).transpose()
                accuracy_value_pair = report_df_pair.loc['accuracy', 'precision']
                report_df_pair = decode_classification_report_labels(report_df_pair, label_encoder_pair)

                blank_row_report_pair = pd.DataFrame({
                    'precision': [''], 'recall': [''], 'f1-score': [''], 'support': ['']
                }, index=[''])

                comparison_info_report_pair = pd.DataFrame({
                    'precision': ['Accuracy:', 'Method:'],
                    'recall': [f'{accuracy_value_pair:.3f}', 'K-fold CV' if pair_use_kfold else 'Train-Test Split'],
                    'f1-score': ['', ''],
                    'support': ['', '']
                }, index=['', ''])

                report_with_info_pair = pd.concat([report_df_pair, blank_row_report_pair, comparison_info_report_pair])

                comparison_key = f"{cat1} vs {cat2}"
                results_data[comparison_key] = {
                    'features': feature_importance_with_info_pair,
                    'report': report_with_info_pair,
                    'accuracy': accuracy_value_pair,
                    'method': 'K-fold CV' if pair_use_kfold else 'Train-Test Split',
                    'hyperparams': best_params_pair,
                }

            except Exception:
                continue

    with pd.ExcelWriter(save_xgb, engine='xlsxwriter') as writer:
        xgb_output(writer, results_data)


def write_embedding_tests(scores, axes, writer):
    counts = scores['Category'].value_counts()
    eligible = counts[counts >= min_required_group_test].index
    if len(eligible) < 2:
        return

    tested = scores[scores['Category'].isin(eligible)]
    groups = tested.groupby('Category', observed=True)
    results = {}
    for axis in axes:
        if tested[axis].nunique() < 2:
            continue
        results[axis] = stats.kruskal(*(group[axis].to_numpy() for _, group in groups))
        sp.posthoc_dunn(tested, val_col=axis, group_col='Category', p_adjust='holm').to_excel(
            writer, sheet_name=f'{axis} tests'
        )
    if not results:
        return

    pd.DataFrame.from_dict(results, orient='index', columns=['Statistic', 'P value']).to_excel(
        writer, sheet_name='Kruskal-Wallis'
    )
    significant = writer.book.add_format({'bg_color': 'yellow'})
    highlight = {'type': 'cell', 'criteria': '<=', 'value': 0.05, 'format': significant}
    writer.sheets['Kruskal-Wallis'].conditional_format(1, 2, len(results), 2, highlight)
    for axis in results:
        writer.sheets[f'{axis} tests'].conditional_format(1, 1, len(eligible), len(eligible), highlight)


def embedding_scores(df_selected, index, values, axes):
    scores = df_selected.loc[index, ['Object ID', 'Category']].reset_index(drop=True)
    return scores.join(pd.DataFrame(values, columns=axes))


def pca(df_selected, df_processed, savefile):
    if len(df_processed) < 2:
        with thread_lock:
            messages.append("PCA requires at least two usable tracks.")
        return None

    model = PCA()
    transformed = model.fit_transform(df_processed)
    cumulative_variance = np.cumsum(model.explained_variance_ratio_)
    n_components = min(len(cumulative_variance), max(2, np.searchsorted(cumulative_variance, 0.95) + 1))
    axes = [f'PC{i + 1}' for i in range(n_components)]
    scores = embedding_scores(df_selected, df_processed.index, transformed[:, :n_components], axes)

    explained = pd.DataFrame({'Explained variance ratio': model.explained_variance_ratio_[:n_components]}, index=axes)
    loadings = pd.DataFrame(model.components_[:n_components].T, index=df_processed.columns, columns=axes)
    with pd.ExcelWriter(f'{savefile}_PCA.xlsx', engine='xlsxwriter') as writer:
        scores.to_excel(writer, sheet_name='PC scores', index=False)
        explained.to_excel(writer, sheet_name='PC explained variance')
        loadings.to_excel(writer, sheet_name='PC features')
        write_embedding_tests(scores, axes, writer)

    with thread_lock:
        messages.append(f"PCA done with {n_components} components explaining {cumulative_variance[n_components - 1]:.1%} of variance.")
    return scores


def make_umap(features, *, n_components=None, n_neighbors=15, min_dist=0.1, seed=random_seed):
    from umap import UMAP

    return UMAP(
        n_components=n_components if n_components is not None else min(4, max(2, features.shape[1]), len(features) - 1),
        n_neighbors=min(n_neighbors, len(features) - 1),
        metric='euclidean',
        min_dist=min_dist,
        init='random',
        compatibility_layout=True,
        random_state=seed,
        n_jobs=1,
    )


def umap_neighbor_overlap(coordinates, reference_neighbors, evaluation_sizes):
    embedded_neighbors = (
        NearestNeighbors(n_neighbors=reference_neighbors.shape[1])
        .fit(coordinates)
        .kneighbors(return_distance=False)
    )
    matched_totals = np.zeros(len(evaluation_sizes), dtype=np.int64)
    for start in range(0, len(coordinates), 2048):
        rows = slice(start, start + 2048)
        matches = reference_neighbors[rows, :, None] == embedded_neighbors[rows, None, :]
        for i, k in enumerate(evaluation_sizes):
            matched_totals[i] += matches[:, :k, :k].sum()
    return np.mean(matched_totals / (len(coordinates) * np.asarray(evaluation_sizes)))


def tune_umap_plot(features):
    n_tracks = len(features)
    neighbor_counts = sorted({min(k, n_tracks - 1) for k in (15, 30, 50)})
    evaluation_sizes = sorted({min(k, (n_tracks - 1) // 4) for k in (15, 50)})
    reference_neighbors = (
        NearestNeighbors(n_neighbors=max(evaluation_sizes))
        .fit(features)
        .kneighbors(return_distance=False)
    )
    minimum_gain = 0.01
    score_column = '2D neighbor overlap'
    baseline_score = np.nan
    best_score = -np.inf
    winner = None
    trials = []
    with thread_lock:
        messages.append(f"Tuning the 2D UMAP plot with {len(neighbor_counts)} settings "
                        f"on all {n_tracks} usable tracks...")
    for i, neighbors in enumerate(neighbor_counts):
        trial = {
            'Components': 2,
            'Neighbors': neighbors,
            'Minimum distance': 0.1,
            'Default': i == 0,
            'Selected': False,
            score_column: np.nan,
        }
        trials.append(trial)
        try:
            model = make_umap(features, n_components=2, n_neighbors=neighbors)
            values = model.fit_transform(features)
            if not np.isfinite(values).all():
                raise ValueError('UMAP returned non-finite coordinates.')
        except (ValueError, RuntimeError) as error:
            trial['Error'] = str(error)
            continue

        if winner is None:
            winner = (i, model, values)
        try:
            score = umap_neighbor_overlap(values, reference_neighbors, evaluation_sizes)
            trial[score_column] = score
        except (ValueError, RuntimeError) as error:
            trial['Error'] = str(error)
            continue

        if i == 0:
            baseline_score = score
        elif np.isfinite(baseline_score) and score < baseline_score + minimum_gain:
            continue
        if score > best_score:
            best_score = score
            winner = (i, model, values)

    if winner is None:
        errors = '; '.join(f"{trial['Neighbors']} neighbors: {trial['Error']}" for trial in trials)
        raise RuntimeError(f'All 2D UMAP candidates failed: {errors}')
    selected, model, values = winner
    trials[selected]['Selected'] = True
    if not np.isfinite(best_score):
        selection = 'First successful fit (no valid overlap scores)'
    elif selected == 0:
        selection = 'Baseline retained'
    elif not np.isfinite(baseline_score):
        selection = 'Best scored fit (baseline unavailable)'
    else:
        selection = 'Broader neighborhood improved overlap'
    metadata = {
        'Parameter selection': selection,
        'Tuning tracks': n_tracks,
        'Tuning selection metric': 'Mean fraction of input neighbors retained in the 2D plot',
        'Overlap evaluation neighbors': ', '.join(map(str, evaluation_sizes)),
        'Tuning seed': random_seed,
        'Minimum absolute overlap gain over baseline': minimum_gain,
    }
    return model, values, pd.DataFrame(trials), metadata


def umap_embedding(df_selected, df_processed, savefile):
    if len(df_processed) < 3:
        with thread_lock:
            messages.append("UMAP requires at least three usable tracks.")
        return None

    trials = None
    if len(df_processed) >= 12:
        model, values, trials, tuning_settings = tune_umap_plot(df_processed)
    else:
        model = make_umap(df_processed, n_components=2)
        values = model.fit_transform(df_processed)
        tuning_settings = {'Parameter selection': '2D baseline (fewer than 12 usable tracks)'}
    with thread_lock:
        messages.append(f"UMAP plot settings: {tuning_settings['Parameter selection']}, "
                        f"{model.n_components} dimensions, {model.n_neighbors} neighbors, "
                        f"minimum distance {model.min_dist:g}.")
    axes = [f'UMAP{i + 1}' for i in range(model.n_components)]
    scores = embedding_scores(df_selected, df_processed.index, values, axes)
    settings = {
        'Components': model.n_components,
        'Neighbors': model.n_neighbors,
        'Metric': model.metric,
        'Minimum distance': model.min_dist,
        'Initialization': model.init,
        'Compatibility layout': model.compatibility_layout,
        'Random seed': model.random_state,
        'Category tests': 'Exploratory tests of individual embedding coordinates',
        **tuning_settings,
    }
    with pd.ExcelWriter(f'{savefile}_UMAP.xlsx', engine='xlsxwriter') as writer:
        scores.to_excel(writer, sheet_name='UMAP scores', index=False)
        pd.DataFrame(settings.items(), columns=['Setting', 'Value']).to_excel(
            writer, sheet_name='UMAP settings', index=False
        )
        if trials is not None:
            trials.to_excel(writer, sheet_name='UMAP tuning', index=False)
        write_embedding_tests(scores, axes, writer)
    with thread_lock:
        messages.append(f"UMAP done with {model.n_components} dimensions.")
    return scores


def preprocess_feature_split(train, test):
    # Fit the slope imputation on the training tracks only.
    log_train, log_test = fill_missing_msd_slope(log_transform_features(train), log_transform_features(test))
    scaler = StandardScaler().fit(log_train)
    scaled_train = scale_features(log_train, scaler)
    selected_train, _ = remove_near_zero_variance(scaled_train)
    if selected_train.empty:
        return selected_train, test.iloc[:, :0]
    groups = detect_correlated_features(selected_train, correlation_threshold)
    train_features, _ = aggregate_correlated_features(selected_train, groups)
    scaled_test = scale_features(log_test, scaler)
    test_features, _ = aggregate_correlated_features(scaled_test, groups)
    return train_features, test_features


def fit_umap_split(train, test):
    train_features, test_features = preprocess_feature_split(train, test)
    if train_features.empty:
        raise ValueError('No varying features in the UMAP training split.')

    model = make_umap(train_features)
    train_values = model.fit_transform(train_features)
    test_values = model.transform(test_features)
    axes = [f'UMAP{i + 1}' for i in range(model.n_components)]
    return (pd.DataFrame(train_values, columns=axes, index=train.index),
            pd.DataFrame(test_values, columns=axes, index=test.index))


def fit_autoencoder(values, n_components):
    width = min(32, max(8, 2 * values.shape[1]))
    model = MLPRegressor(
        hidden_layer_sizes=(width, n_components, width),
        activation='tanh',
        solver='adam',
        learning_rate_init=0.003,
        max_iter=800,
        random_state=random_seed,
    )
    # Report the epoch cap with the affected fit and its reconstruction error.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message=r'Stochastic Optimizer: Maximum iterations ',
                                category=ConvergenceWarning)
        return model.fit(values, values)


def autoencoder_pca_comparison(raw_features, n_components):
    ae_column, pca_column = 'Held-out autoencoder RMSE', 'Held-out PCA RMSE'
    errors = pd.DataFrame(index=raw_features.index, columns=['Fold', ae_column, pca_column], dtype=float)
    folds = []
    splitter = KFold(n_splits=5, shuffle=True, random_state=random_seed)
    for fold, (train_rows, test_rows) in enumerate(splitter.split(raw_features), 1):
        train, test = preprocess_feature_split(raw_features.iloc[train_rows], raw_features.iloc[test_rows])
        varying = train.columns[train.var(ddof=0) > np.finfo(float).eps]
        test_index = raw_features.index[test_rows]
        errors.loc[test_index, 'Fold'] = fold
        details = {'Fold': fold, 'Training tracks': len(train_rows), 'Test tracks': len(test_rows),
                   'Features': len(varying)}
        if len(varying) < 2:
            details['Status'] = 'Skipped: fewer than two varying features in training data'
        else:
            dimensions = min(n_components, len(varying) - 1)
            x_train, x_test = train[varying].to_numpy(), test[varying].to_numpy()
            ae = fit_autoencoder(x_train, dimensions)
            pca_model = PCA(n_components=dimensions).fit(x_train)
            pca_reconstruction = pca_model.inverse_transform(pca_model.transform(x_test))
            ae_error = np.sqrt(np.mean((x_test - ae.predict(x_test)) ** 2, axis=1))
            pca_error = np.sqrt(np.mean((x_test - pca_reconstruction) ** 2, axis=1))
            errors.loc[test_index, [ae_column, pca_column]] = np.column_stack((ae_error, pca_error))
            details.update({'Dimensions': dimensions, 'Training epochs': ae.n_iter_,
                            'Epoch limit reached': ae.n_iter_ >= ae.max_iter, 'Final training loss': ae.loss_,
                            'Mean autoencoder RMSE': ae_error.mean(),
                            'Mean PCA RMSE': pca_error.mean()})
        folds.append(details)
    folds.append({'Fold': 'Overall', 'Test tracks': errors[ae_column].count(),
                  'Mean autoencoder RMSE': errors[ae_column].mean(), 'Mean PCA RMSE': errors[pca_column].mean()})
    return errors, pd.DataFrame(folds)


def autoencoder_embedding(df_selected, df_processed, savefile):
    varying = df_processed.columns[df_processed.var(ddof=0) > np.finfo(float).eps]
    if len(df_processed) < 12 or len(varying) < 2:
        with thread_lock:
            messages.append('Autoencoder requires at least 12 usable tracks and two varying features.')
        return None

    n_components = min(4, len(varying) - 1)
    values = df_processed[varying].to_numpy()
    model = fit_autoencoder(values, n_components)
    latent = values
    for weights, intercept in zip(model.coefs_[:2], model.intercepts_[:2]):
        latent = np.tanh(latent @ weights + intercept)
    axes = [f'AE{i + 1}' for i in range(n_components)]
    scores = embedding_scores(df_selected, df_processed.index, latent, axes)

    residual = values - model.predict(values)
    raw_features = df_selected.loc[df_processed.index].drop(columns=['Object ID', 'Category'])
    errors, comparison = autoencoder_pca_comparison(raw_features, n_components)
    full_hit_limit = model.n_iter_ >= model.max_iter
    fold_hit_limit = comparison.get('Epoch limit reached', pd.Series(False, index=comparison.index)).eq(True)
    capped_folds = ', '.join(str(fold) for fold in comparison.loc[fold_hit_limit, 'Fold'])
    track_errors = scores[['Object ID', 'Category']].join(errors.reset_index(drop=True))
    track_errors['Full-fit autoencoder RMSE'] = np.sqrt(np.mean(residual ** 2, axis=1))
    track_errors = track_errors.sort_values('Held-out autoencoder RMSE', ascending=False)
    feature_errors = pd.DataFrame({
        'Feature': varying,
        'Full-fit MAE': np.mean(np.abs(residual), axis=0),
        'Full-fit RMSE': np.sqrt(np.mean(residual ** 2, axis=0)),
    }).sort_values('Full-fit RMSE', ascending=False)
    settings = {
        'Tracks': len(values), 'Input features': len(varying), 'Latent dimensions': n_components,
        'Training epochs': model.n_iter_, 'Epoch limit': model.max_iter, 'Random seed': random_seed,
        'Full fit reached epoch limit': full_hit_limit, 'Full-fit final training loss': model.loss_,
        'CV folds reaching epoch limit': capped_folds or 'None',
        'Validation': 'Five-fold track-level CV with preprocessing fitted within each fold',
        'Error units': 'Transformed and scaled summary features after correlated-feature aggregation',
    }
    with pd.ExcelWriter(f'{savefile}_Autoencoder.xlsx', engine='xlsxwriter') as writer:
        scores.to_excel(writer, sheet_name='AE scores', index=False)
        track_errors.to_excel(writer, sheet_name='Track reconstruction', index=False)
        feature_errors.to_excel(writer, sheet_name='Feature reconstruction', index=False)
        comparison.to_excel(writer, sheet_name='PCA comparison', index=False)
        pd.DataFrame(settings.items(), columns=['Setting', 'Value']).to_excel(
            writer, sheet_name='Autoencoder settings', index=False
        )
    with thread_lock:
        affected = ['full fit'] if full_hit_limit else []
        if capped_folds:
            affected.append(f'CV folds {capped_folds}')
        if affected:
            messages.append(f"Autoencoder reached {model.max_iter} epochs in {' and '.join(affected)}. "
                            "See the Autoencoder workbook for reconstruction errors.")
        messages.append(f'Autoencoder done with {n_components} latent dimensions.')
    return scores


def run_xgb_features(df, savefile, verbose, suffix):
    selected, _, _ = prepare_data_for_analysis(df, min_required_xgb)
    if selected is None or selected['Category'].nunique() < 2:
        return
    if verbose:
        with pd.ExcelWriter(f'{savefile}_XGB{suffix}_Verbose.xlsx', engine='xlsxwriter') as writer:
            features, categories, _, _ = preprocess_features_with_variance_filter(selected, writer, "XGBoost")
    else:
        features, categories, _, _ = preprocess_features_with_variance_filter(selected, None, "XGBoost")

    if not features.empty and categories.nunique() >= 2:
        xgboost(selected, savefile, features, categories, suffix)


def ml_analysis(df_sum, parameters, savefile):
    with thread_lock:
        messages.append("Starting machine learning analysis...")
    tic = time.time()

    exclude_features = []
    if parameters['arrest_limit'] == 0 and 'Arrest Coefficient' in df_sum.columns:
        exclude_features.append('Arrest Coefficient')
    if 'Convex Hull Volume' in df_sum.columns and (
            'z_col_name' not in parameters or parameters['z_col_name'] is None or
            (df_sum['Convex Hull Volume'] == 0).all()):
        exclude_features.append('Convex Hull Volume')
    df_sum = df_sum.drop(columns=exclude_features, errors='ignore')
    df_selected = apply_category_filter(df_sum, parameters.get('pca_filter'))

    verbose = parameters.get('verbose', False)
    processed = pd.DataFrame()
    if not df_selected.empty:
        if verbose:
            with pd.ExcelWriter(f'{savefile}_PCA_Verbose.xlsx', engine='xlsxwriter') as writer:
                processed, _, _, _ = preprocess_features_with_variance_filter(df_selected, writer, "Embedding")
        else:
            processed, _, _, _ = preprocess_features_with_variance_filter(df_selected, None, "Embedding")

    df_pcscores = df_umap = df_autoencoder = None
    has_varying_features = not processed.empty and (processed.var(ddof=0) > np.finfo(float).eps).any()
    if not has_varying_features:
        with thread_lock:
            messages.append("PCA, UMAP, and autoencoder skipped: no varying features remain after preprocessing.")
    else:
        with thread_lock:
            messages.append("Starting PCA...")
        df_pcscores = safe_ml_operation(pca, "PCA", df_selected, processed, savefile)
    complete_progress_step("PCA")

    if has_varying_features:
        with thread_lock:
            messages.append("Starting UMAP...")
        df_umap = safe_ml_operation(umap_embedding, "UMAP", df_selected, processed, savefile)
    complete_progress_step("UMAP")

    if has_varying_features:
        with thread_lock:
            messages.append("Starting autoencoder...")
        df_autoencoder = safe_ml_operation(autoencoder_embedding, "Autoencoder", df_selected, processed, savefile)
    complete_progress_step("Autoencoder")

    if parameters.get('infile_categories', True):
        valid_tracks = df_selected.loc[processed.index]
        counts = df_selected['Category'].value_counts()
        eligible = counts[counts >= min_required_xgb].index
        if valid_tracks.loc[valid_tracks['Category'].isin(eligible), 'Category'].nunique() >= 2:
            with thread_lock:
                messages.append("Starting XGBoost...")
            safe_ml_operation(run_xgb_features, None, df_selected, savefile, verbose, "-Features")
            if df_pcscores is not None:
                safe_ml_operation(run_xgb_features, None, df_pcscores, savefile, verbose, "-PCscores")
            if df_umap is not None:
                selected, categories, raw_features = prepare_data_for_analysis(valid_tracks, min_required_xgb)
                if categories is not None and categories.nunique() >= 2:
                    safe_ml_operation(xgboost, None, selected, savefile, raw_features, categories, "-UMAPscores",
                                      use_umap=True)
        else:
            with thread_lock:
                messages.append("XGBoost skipped: fewer than two eligible categories remain.")
        complete_progress_step("XGB")

    with thread_lock:
        messages.append(f"Machine learning analysis done in {int(time.time() - tic)} seconds.")
        messages.append('')
    return df_pcscores, df_umap, df_autoencoder
