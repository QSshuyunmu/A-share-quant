"""ML多因子选股系统 —— LightGBM 模型训练模块"""

import os
import json
import logging
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from config import LGBM_PARAMS, TRAIN_RATIO, CACHE_DIR, USE_LAMBDARANK, LAMBDARANK_EVAL_AT

logger = logging.getLogger('model_trainer')


def split_by_time(X, y):
    """时间序列切分：前 TRAIN_RATIO 比例的时间区间为训练集，其余为测试集

    严格按日期顺序切分，避免数据穿越（未来信息泄漏到训练集）。

    Returns
    -------
    X_train, X_test, y_train, y_test, train_dates, test_dates
    """
    dates = X.index.get_level_values('date')
    unique_dates = dates.unique().sort_values()
    n_train = int(len(unique_dates) * TRAIN_RATIO)
    split_date = unique_dates[n_train - 1]

    train_mask = dates <= split_date
    test_mask = dates > split_date

    X_train = X[train_mask]
    X_test = X[test_mask]
    y_train = y[train_mask]
    y_test = y[test_mask]

    logger.info(f'Train period: {unique_dates[0].date()} ~ {split_date.date()} '
                f'({len(X_train)} samples)')
    logger.info(f'Test period:  {unique_dates[n_train].date()} ~ '
                f'{unique_dates[-1].date()} ({len(X_test)} samples)')

    return X_train, X_test, y_train, y_test, unique_dates[:n_train], unique_dates[n_train:]


def compute_ic(y_true, y_pred):
    """计算 Rank IC (Spearman 相关系数)

    按日期分组计算截面 IC，再取均值。
    """
    df = pd.DataFrame({'date': y_true.index.get_level_values('date'),
                       'y': y_true.values,
                       'pred': y_pred.values})
    ic_series = df.groupby('date').apply(
        lambda g: g['y'].corr(g['pred'], method='spearman')
    )
    return ic_series


def train_model(X_train, y_train, X_test, y_test, params=None):
    """训练 LightGBM 模型（支持 LambdaRank 排序优化）

    Returns
    -------
    model : trained LightGBM Booster
    metrics : dict of evaluation metrics
    """
    if params is None:
        params = LGBM_PARAMS.copy()
        # Try loading optimized params from Optuna tuning
        best_path = os.path.join(CACHE_DIR, 'best_params.json')
        if os.path.exists(best_path):
            try:
                with open(best_path) as f:
                    best = json.load(f)
                params.update(best)
                logger.info(f'Loaded Optuna best params from {best_path}')
            except Exception:
                pass

    if USE_LAMBDARANK:
        params['objective'] = 'lambdarank'
        params['metric'] = 'ndcg'
        params['lambdarank_truncation_level'] = LAMBDARANK_EVAL_AT[0]
        # 排序确保同日期样本连续（group 要求）
        X_train = X_train.sort_index(level='date')
        y_train = y_train.loc[X_train.index]
        X_test = X_test.sort_index(level='date')
        y_test = y_test.loc[X_test.index]
        train_dates = X_train.index.get_level_values('date')
        group = train_dates.value_counts(sort=False).reindex(
            train_dates.unique()).values.tolist()
        test_dates = X_test.index.get_level_values('date')
        eval_group = [test_dates.value_counts(sort=False).reindex(
            test_dates.unique()).values.tolist()]
        logger.info(f'LambdaRank enabled: {len(group)} groups, '
                    f'avg group size={np.mean(group):.0f}')

    logger.info(f'LightGBM params: {params}')
    logger.info(f'Training: {X_train.shape[0]} samples × {X_train.shape[1]} features')

    model = lgb.LGBMRegressor(**params)

    if USE_LAMBDARANK:
        model.fit(
            X_train, y_train,
            group=group,
            eval_set=[(X_test, y_test)],
            eval_group=eval_group,
            callbacks=[lgb.early_stopping(20)],
        )
    else:
        model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            eval_metric='l2',
            callbacks=[lgb.early_stopping(20)],
        )

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Remove NaN predictions (can happen at tree traversal edge cases)
    train_mask = ~np.isnan(y_pred_train)
    test_mask = ~np.isnan(y_pred_test)

    y_train_c = y_train[train_mask]
    y_pred_train_c = y_pred_train[train_mask]
    y_test_c = y_test[test_mask]
    y_pred_test_c = y_pred_test[test_mask]

    # --- Regression metrics ---
    metrics = {
        'train_mse': mean_squared_error(y_train_c, y_pred_train_c),
        'test_mse': mean_squared_error(y_test_c, y_pred_test_c),
        'train_mae': mean_absolute_error(y_train_c, y_pred_train_c),
        'test_mae': mean_absolute_error(y_test_c, y_pred_test_c),
        'train_r2': r2_score(y_train_c, y_pred_train_c),
        'test_r2': r2_score(y_test_c, y_pred_test_c),
    }

    logger.info('\n' + '=' * 50)
    logger.info('  MODEL EVALUATION')
    logger.info('=' * 50)
    logger.info(f'  Train MSE:  {metrics["train_mse"]:.6f}')
    logger.info(f'  Test  MSE:  {metrics["test_mse"]:.6f}')
    logger.info(f'  Train MAE:  {metrics["train_mae"]:.4f}')
    logger.info(f'  Test  MAE:  {metrics["test_mae"]:.4f}')
    logger.info(f'  Train R²:   {metrics["train_r2"]:.4f}')
    logger.info(f'  Test  R²:   {metrics["test_r2"]:.4f}')

    # --- Rank IC ---
    ic_train = compute_ic(y_train_c, pd.Series(y_pred_train_c, index=y_train_c.index))
    ic_test = compute_ic(y_test_c, pd.Series(y_pred_test_c, index=y_test_c.index))

    metrics['train_ic_mean'] = ic_train.mean()
    metrics['test_ic_mean'] = ic_test.mean()
    metrics['train_ic_ir'] = ic_train.mean() / ic_train.std() if ic_train.std() > 0 else 0
    metrics['test_ic_ir'] = ic_test.mean() / ic_test.std() if ic_test.std() > 0 else 0

    logger.info(f'\n  Rank IC (Spearman):')
    logger.info(f'  Train IC Mean:  {metrics["train_ic_mean"]:.4f}')
    logger.info(f'  Test  IC Mean:  {metrics["test_ic_mean"]:.4f}')
    logger.info(f'  Train IC IR:    {metrics["train_ic_ir"]:.2f}')
    logger.info(f'  Test  IC IR:    {metrics["test_ic_ir"]:.2f}')
    logger.info('=' * 50)

    return model, metrics, ic_test


def plot_feature_importance(model, feature_cols, save_path=None):
    """绘制特征重要性条形图"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if save_path is None:
        save_path = f'{CACHE_DIR}/feature_importance.png'

    importance = model.feature_importances_
    total = importance.sum()
    importance_norm = importance / total if total > 0 else importance
    idx = np.argsort(importance_norm)
    names = [feature_cols[i] for i in idx]
    values = importance_norm[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(values)), values, color='steelblue', edgecolor='white')
    ax.set_yticks(range(len(values)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Importance (normalized gain)')
    ax.set_title('LightGBM Feature Importance', fontweight='bold', fontsize=13)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
                f'{val:.1%}', va='center', fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'Feature importance chart saved to: {save_path}')

    return dict(zip([feature_cols[i] for i in idx[::-1]], values[::-1]))


def plot_ic_series(ic_series, save_path=None):
    """绘制滚动 IC 序列"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if save_path is None:
        save_path = f'{CACHE_DIR}/ic_series.png'

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ic_series.index, ic_series.values, color='steelblue', linewidth=0.8)
    ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax.axhline(y=ic_series.mean(), color='green', linestyle='--', alpha=0.7,
               label=f'Mean IC = {ic_series.mean():.4f}')
    ax.fill_between(ic_series.index, 0, ic_series.values,
                    where=ic_series.values > 0, color='green', alpha=0.15)
    ax.fill_between(ic_series.index, 0, ic_series.values,
                    where=ic_series.values < 0, color='red', alpha=0.15)
    ax.set_ylabel('Rank IC')
    ax.set_title('Rolling Rank IC (Spearman)', fontweight='bold', fontsize=13)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'IC series chart saved to: {save_path}')


def run_training(X, y, feature_cols):
    """完整训练流水线

    Parameters
    ----------
    X : (M × F) DataFrame
    y : (M,) Series
    feature_cols : list of str

    Returns
    -------
    model, metrics, predictions (test set)
    """
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Drop any rows with NaN in features or labels
    valid = ~(X.isna().any(axis=1) | y.isna())
    X = X[valid]
    y = y[valid]
    logger.info(f'After NaN removal: {len(X)} samples')

    X_train, X_test, y_train, y_test, train_dates, test_dates = \
        split_by_time(X, y)

    # ── LassoCV 特征筛选 ──
    from config import CACHE_DIR
    from sklearn.linear_model import LassoCV
    from sklearn.model_selection import TimeSeriesSplit as TSS
    selected_features = feature_cols
    X_train_fs = X_train
    X_test_fs = X_test
    if len(feature_cols) > 20:
        try:
            # Subsample for speed if >50000 samples
            n_sample = min(len(X_train), 50000)
            sample_mask = np.random.RandomState(42).choice(
                len(X_train), n_sample, replace=False)
            X_sample = X_train.iloc[sample_mask]
            y_sample = y_train.iloc[sample_mask]
            lasso = LassoCV(cv=TSS(n_splits=3), max_iter=2000,
                           n_alphas=20, random_state=42, n_jobs=-1)
            lasso.fit(X_sample.values, y_sample.values)
            coef = lasso.coef_
            nonzero = [i for i, c in enumerate(coef) if abs(c) > 1e-8]
            if len(nonzero) >= 10:
                selected_features = [feature_cols[i] for i in nonzero]
                X_train_fs = X_train.iloc[:, nonzero]
                X_test_fs = X_test.iloc[:, nonzero]
                n_dropped = len(feature_cols) - len(selected_features)
                logger.info(f'LassoCV feature selection: {n_dropped} features dropped, '
                           f'{len(selected_features)} retained')
                logger.info(f'  Dropped: {[feature_cols[i] for i in range(len(feature_cols)) if i not in nonzero][:5]}...')
            else:
                logger.info(f'LassoCV kept <10 features, using all {len(feature_cols)}')
        except Exception as e:
            logger.warning(f'LassoCV feature selection failed: {e}, using all features')

    model, metrics, ic_test = train_model(X_train_fs, y_train, X_test_fs, y_test)

    y_pred_test = pd.Series(
        model.predict(X_test_fs), index=y_test.index, name='prediction')

    importance = plot_feature_importance(model, selected_features)
    plot_ic_series(ic_test)

    # 打印特征重要性排名
    logger.info('\n  FEATURE IMPORTANCE (top 6):')
    for name, imp in list(importance.items())[:6]:
        logger.info(f'    {name:<20s} {imp:.1%}')

    return model, metrics, pd.Series(y_pred_test, index=y_test.index), y_test


def train_ensemble(X_train, y_train, X_test, y_test):
    """多模型集成: LightGBM + XGBoost → Ridge 元模型"""
    import xgboost as xgb
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error

    logger.info('Training LightGBM ...')
    lgb_params = LGBM_PARAMS.copy()
    best_path = os.path.join(CACHE_DIR, 'best_params.json')
    if os.path.exists(best_path):
        try:
            with open(best_path) as f:
                best = json.load(f)
            lgb_params.update(best)
            logger.info(f'Loaded Optuna best params for ensemble LGBM')
        except Exception:
            pass

    if USE_LAMBDARANK:
        lgb_params['objective'] = 'lambdarank'
        lgb_params['metric'] = 'ndcg'
        lgb_params['lambdarank_truncation_level'] = LAMBDARANK_EVAL_AT[0]
        X_train_s = X_train.sort_index(level='date')
        y_train_s = y_train.loc[X_train_s.index]
        X_test_s = X_test.sort_index(level='date')
        y_test_s = y_test.loc[X_test_s.index]
        train_dates = X_train_s.index.get_level_values('date')
        group = train_dates.value_counts(sort=False).reindex(
            train_dates.unique()).values.tolist()
        test_dates = X_test_s.index.get_level_values('date')
        eval_group = [test_dates.value_counts(sort=False).reindex(
            test_dates.unique()).values.tolist()]
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(X_train_s, y_train_s,
                      group=group,
                      eval_set=[(X_test_s, y_test_s)],
                      eval_group=eval_group,
                      callbacks=[lgb.early_stopping(20)])
        lgb_pred_train = lgb_model.predict(X_train)
        lgb_pred_test = lgb_model.predict(X_test)
    else:
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_model.fit(X_train, y_train,
                      eval_set=[(X_test, y_test)],
                      eval_metric='l2',
                      callbacks=[lgb.early_stopping(20)])
        lgb_pred_train = lgb_model.predict(X_train)
        lgb_pred_test = lgb_model.predict(X_test)

    logger.info('Training XGBoost ...')
    xgb_params = {
        'n_estimators': 200, 'learning_rate': 0.05,
        'max_depth': 6, 'subsample': 0.8, 'colsample_bytree': 0.8,
        'reg_alpha': 0.1, 'reg_lambda': 0.1, 'random_state': 42,
        'n_jobs': -1, 'verbosity': 0,
    }
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
    xgb_pred_train = xgb_model.predict(X_train)
    xgb_pred_test = xgb_model.predict(X_test)

    # CatBoost (optional: falls back gracefully if not installed)
    cb_pred_train, cb_pred_test = None, None
    cb_model = None
    try:
        from catboost import CatBoostRegressor
        cb_params = {
            'iterations': 200, 'learning_rate': 0.05,
            'depth': 6, 'random_seed': 42,
            'verbose': False, 'allow_writing_files': False,
        }
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(X_train, y_train,
                     eval_set=(X_test, y_test),
                     early_stopping_rounds=20)
        cb_pred_train = cb_model.predict(X_train)
        cb_pred_test = cb_model.predict(X_test)
        logger.info('CatBoost model trained')
    except ImportError:
        logger.info('CatBoost not installed, skipping in ensemble')

    # MLP (sklearn: always available)
    from sklearn.neural_network import MLPRegressor
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(64, 32), activation='relu',
        alpha=0.001, batch_size=256, learning_rate='adaptive',
        max_iter=200, random_state=42, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=10)
    mlp_model.fit(X_train, y_train)
    mlp_pred_train = mlp_model.predict(X_train)
    mlp_pred_test = mlp_model.predict(X_test)
    logger.info('MLP model trained')

    # Stacking: Ridge meta-model on all base model predictions
    preds_train = [lgb_pred_train, xgb_pred_train, mlp_pred_train]
    preds_test = [lgb_pred_test, xgb_pred_test, mlp_pred_test]
    coef_labels = ['LGB', 'XGB', 'MLP']
    if cb_pred_train is not None:
        preds_train.append(cb_pred_train)
        preds_test.append(cb_pred_test)
        coef_labels.append('CB')

    X_meta_train = np.column_stack(preds_train)
    X_meta_test = np.column_stack(preds_test)

    ridge = Ridge(alpha=0.1)
    ridge.fit(X_meta_train, y_train)
    y_pred_ens = ridge.predict(X_meta_test)

    mse_lgb = mean_squared_error(y_test, lgb_pred_test)
    mse_ens = mean_squared_error(y_test, y_pred_ens)

    ic_lgb = compute_ic(
        y_test, pd.Series(lgb_pred_test, index=y_test.index)).mean()
    ic_ens = compute_ic(
        y_test, pd.Series(y_pred_ens, index=y_test.index)).mean()

    logger.info(f'  LGB MSE={mse_lgb:.6f} IC={ic_lgb:.4f}')
    logger.info(f'  ENS MSE={mse_ens:.6f} IC={ic_ens:.4f}')

    coef_str = ' '.join(f'{l}={ridge.coef_[i]:.3f}'
                        for i, l in enumerate(coef_labels))
    logger.info(f'  Ridge weights: {coef_str}')

    return lgb_model, xgb_model, ridge, {
        'lgb_mse': mse_lgb, 'ensemble_mse': mse_ens,
        'lgb_ic': ic_lgb, 'ensemble_ic': ic_ens,
    }
