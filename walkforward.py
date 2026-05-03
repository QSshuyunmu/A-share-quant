"""
Walk-Forward 滚动验证 — 真实外样本评估，防止过拟合

每 120 天重训一次，预测接下来 10 天。
逐日记录 Rank IC，最后汇总 IC 均值/IR/绘制 IC 衰减曲线。
"""

import os
import sys
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('walkforward')

import lightgbm as lgb

from config import LGBM_PARAMS, FORWARD_RETURN_DAYS, CACHE_DIR
from data_loader import load_ohlcv, load_market_cap
from nlp_processor import generate_mock_sentiment
from factor_builder import build_features


def walk_forward_validate(train_window=120, step=10, min_train=250):
    """滚动窗口验证

    Parameters:
        train_window: 每次训练用的历史天数
        step:         预测窗口天数（每次重训间隔）
        min_train:    最小训练天数（前 min_train 天静默）

    Returns:
        dict with dates, ic_series, summary
    """
    data = load_ohlcv(force_download=False)
    sentiment = generate_mock_sentiment(data['close'])
    logger.warning('Using MOCK NLP sentiment — NLP IC in walk-forward '
                   'reflects random noise, not real signal')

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

    # Clean NaN
    valid = ~(X.isna().any(axis=1) | y.isna())
    X, y = X[valid], y[valid]

    dates = X.index.get_level_values('date').unique().sort_values()
    T = len(dates)

    logger.info(f'Total data: {T} days, {len(X)} samples')
    logger.info(f'Walk-Forward: train={train_window}d, step={step}d, '
                f'min_train={min_train}d')

    ic_records = []  # (date, ic)
    n_iter = len(range(min_train, T, step))
    iter_start = time.time()
    prev_elapsed = 0

    for iter_idx, pred_start in enumerate(range(min_train, T, step)):
        pred_end = min(pred_start + step, T)

        train_start = max(0, pred_start - train_window)
        train_dates = dates[train_start:pred_start]
        pred_dates = dates[pred_start:pred_end]

        iter_i_start = time.time()

        # Train data
        X_train = X.loc[X.index.get_level_values('date').isin(train_dates)]
        y_train = y.loc[y.index.get_level_values('date').isin(train_dates)]

        if len(X_train) < 100:
            continue

        # Train
        wf_params = LGBM_PARAMS.copy()
        best_path = os.path.join(CACHE_DIR, 'best_params.json')
        if os.path.exists(best_path):
            try:
                with open(best_path) as f:
                    best = json.load(f)
                wf_params.update(best)
            except Exception:
                pass
        model = lgb.LGBMRegressor(**wf_params)
        model.fit(X_train, y_train)

        # Predict each day in prediction window
        n_pred_days = 0
        for pdate in pred_dates:
            X_pred = X.loc[X.index.get_level_values('date') == pdate]
            y_true = y.loc[y.index.get_level_values('date') == pdate]

            if len(X_pred) < 5:
                continue

            y_hat = model.predict(X_pred)
            common_idx = X_pred.index.intersection(y_true.index)
            if len(common_idx) < 5:
                continue

            try:
                ic, _ = spearmanr(
                    y_hat[:len(common_idx)],
                    y_true.loc[common_idx].values)
                if not np.isnan(ic):
                    ic_records.append({'date': pdate, 'IC': ic})
                    n_pred_days += 1
            except Exception:
                pass

        iter_elapsed = time.time() - iter_i_start
        prev_elapsed = time.time() - iter_start
        avg_time = prev_elapsed / (iter_idx + 1)
        eta = (n_iter - iter_idx - 1) * avg_time

        # Progress: every iteration
        n_so_far = len(ic_records)
        recent_ic = np.mean([r['IC'] for r in ic_records[-10:]]) if ic_records else 0
        total_samples = len(X_train)
        logger.info(
            f'  [{iter_idx+1}/{n_iter}] train={train_dates[0].date()}..{pred_dates[0].date()} '
            f'samples={total_samples} fit={iter_elapsed:.1f}s '
            f'IC={recent_ic:.4f}({n_so_far}days) '
            f'ETA={eta/60:.0f}m{eta%60:.0f}s')

    ic_df = pd.DataFrame(ic_records)
    ic_df = ic_df.set_index('date').sort_index()
    ic_series = ic_df['IC']

    logger.info(f'Walk-Forward complete: {len(ic_series)} prediction days')

    if len(ic_series) > 0:
        mean_ic = ic_series.mean()
        ic_ir = mean_ic / ic_series.std() if ic_series.std() > 0 else 0
        win_rate = (ic_series > 0).mean() * 100

        logger.info(f'\n{"=" * 50}')
        logger.info(f'  WALK-FORWARD RESULTS')
        logger.info(f'{"=" * 50}')
        logger.info(f'  Mean IC:      {mean_ic:.4f}')
        logger.info(f'  IC Std:       {ic_series.std():.4f}')
        logger.info(f'  IC IR:        {ic_ir:.2f}')
        logger.info(f'  Win Rate:     {win_rate:.1f}%')
        logger.info(f'  N days:       {len(ic_series)}')
        logger.info(f'{"=" * 50}')
    else:
        mean_ic, ic_ir, win_rate = 0, 0, 0

    return {
        'ic_series': ic_series,
        'mean_ic': mean_ic,
        'ic_ir': ic_ir,
        'win_rate': win_rate,
        'n_days': len(ic_series),
    }


def plot_ic_decay(result, save_path=None):
    """绘制 IC 衰减曲线 + 滚动 IC"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if save_path is None:
        save_path = 'D:/quant_strategy/ml_factor/cache/ic_decay.png'

    ic = result['ic_series']
    rolling = ic.rolling(20).mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                   gridspec_kw={'height_ratios': [2, 1]})

    ax1.plot(ic.index, ic.values, color='steelblue', alpha=0.4, lw=0.5,
             label=f'Daily IC (mean={ic.mean():.4f})')
    ax1.plot(rolling.index, rolling.values, color='red', lw=1.5,
             label='20-day Rolling IC')
    ax1.axhline(y=0, color='gray', ls='--')
    ax1.axhline(y=ic.mean(), color='green', ls='--', alpha=0.7)
    ax1.set_ylabel('Rank IC')
    ax1.set_title('Walk-Forward IC Decay Curve', fontweight='bold', fontsize=13)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # Cumulative IC
    cum_ic = ic.cumsum()
    ax2.fill_between(cum_ic.index, 0, cum_ic.values,
                     where=cum_ic > 0, color='green', alpha=0.3,
                     label=f'Cumulative IC = {cum_ic.iloc[-1]:.2f}')
    ax2.fill_between(cum_ic.index, 0, cum_ic.values,
                     where=cum_ic < 0, color='red', alpha=0.3)
    ax2.axhline(y=0, color='gray', ls='--')
    ax2.set_ylabel('Cumulative IC')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'IC decay chart saved to: {save_path}')


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Walk-Forward Validation')
    ap.add_argument('--horizon', type=int, default=None,
                    help='Forward return days (default from config)')
    ap.add_argument('--train-window', type=int, default=120)
    ap.add_argument('--step', type=int, default=10)
    args = ap.parse_args()

    if args.horizon is not None:
        import config
        config.FORWARD_RETURN_DAYS = args.horizon
        logger.info(f'Overriding FORWARD_RETURN_DAYS={args.horizon}')

    result = walk_forward_validate(
        train_window=args.train_window, step=args.step, min_train=250)
    if result['n_days'] > 0:
        plot_ic_decay(result)
        logger.info(f'\nSummary: IC={result["mean_ic"]:.4f}, '
                    f'IR={result["ic_ir"]:.2f}, WR={result["win_rate"]:.1f}%')
