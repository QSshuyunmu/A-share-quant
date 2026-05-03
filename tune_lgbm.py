"""Optuna 超参自动调优 for LightGBM

Usage:
  python tune_lgbm.py          # 搜索 200 trials (5-fold TimeSeriesSplit)
  python tune_lgbm.py 100      # 搜索 100 trials
"""

import sys
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('optuna')

import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr

from data_loader import load_ohlcv, load_market_cap
from nlp_processor import generate_mock_sentiment
from factor_builder import build_features
from config import LGBM_PARAMS, STOCKS

SAVE_PATH = 'D:/quant_strategy/ml_factor/cache/best_params.json'


def objective(trial):
    """Optuna objective: maximize Rank IC on hold-out validation"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 400),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 15, 127),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-4, 1.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-4, 1.0, log=True),
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1,
    }

    # Build features
    data = load_ohlcv(force_download=False)
    sentiment = generate_mock_sentiment(data['close'])

    north_flow = None
    try:
        from data_loader import load_north_flow
        north_flow = load_north_flow()
    except Exception:
        pass

    fundamentals = None
    try:
        from fundamental_loader import get_all_fundamental_factors
        from config import STOCKS
        fundamentals = get_all_fundamental_factors(STOCKS, data['close'].index)
    except Exception:
        pass

    market_cap = load_market_cap(data['close'])
    X, y, _ = build_features(
        data['close'], data['open'], data['high'], data['low'],
        data['volume'], data['return'], sentiment, north_flow, fundamentals,
        market_cap=market_cap)

    valid = ~(X.isna().any(axis=1) | y.isna())
    X, y = X[valid], y[valid]

    dates = X.index.get_level_values('date').unique().sort_values()
    n_splits = 5
    ics = []

    for fold, (train_idx, val_idx) in enumerate(
            TimeSeriesSplit(n_splits=n_splits).split(dates)):
        train_dates = dates[train_idx]
        val_dates = dates[val_idx]

        X_train = X.loc[X.index.get_level_values('date').isin(train_dates)]
        y_train = y.loc[y.index.get_level_values('date').isin(train_dates)]
        X_val = X.loc[X.index.get_level_values('date').isin(val_dates)]
        y_val = y.loc[y.index.get_level_values('date').isin(val_dates)]

        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        pred_df = pd.DataFrame({
            'date': X_val.index.get_level_values('date'),
            'y': y_val.values, 'pred': y_pred,
        })

        ic_fold = pred_df.groupby('date').apply(
            lambda g: spearmanr(g['y'], g['pred'])[0]
        ).mean()
        ics.append(ic_fold if not np.isnan(ic_fold) else 0.0)

    mean_ic = np.mean(ics)
    logger.info(f'  Trial {trial.number}: IC={mean_ic:.4f} '
                f'params={params["n_estimators"]},{params["learning_rate"]:.3f}')
    return mean_ic


if __name__ == '__main__':
    import optuna

    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    logger.info(f'Starting Optuna tuning ({n_trials} trials) ...')

    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best['random_state'] = 42
    best['n_jobs'] = -1
    best['verbose'] = -1

    logger.info(f'\nBest IC: {study.best_value:.4f}')
    logger.info(f'Best params: {best}')

    with open(SAVE_PATH, 'w') as f:
        json.dump(best, f, indent=2)
    logger.info(f'Best params saved to {SAVE_PATH}')

    # Print comparison
    print('\n' + '=' * 50)
    print('  DEFAULT vs OPTUNA BEST')
    print('=' * 50)
    print(f'  {"Param":<22s} {"Default":>12s} {"Best":>12s}')
    print('  ' + '-' * 46)
    for k in sorted(set(list(LGBM_PARAMS.keys()) + list(best.keys()))):
        d = str(LGBM_PARAMS.get(k, '-'))
        b = str(best.get(k, '-'))
        if k in ('random_state', 'n_jobs', 'verbose'):
            continue
        print(f'  {k:<22s} {d:>12s} {b:>12s}')
    print('=' * 50)
