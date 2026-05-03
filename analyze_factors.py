"""因子 IC 分析器 —— 计算每个因子的日频 Rank IC，识别有效因子和噪声因子

Usage:
  python analyze_factors.py          # 全量分析 1287 days
  python analyze_factors.py --quick  # 最近 60 days 快速分析
"""

import sys
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-7s | %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger('factor_analysis')


def analyze_factors(prices, opens, highs, lows, volumes, returns, north_flow=None,
                    basics=None, recent_days=None):
    """逐因子计算 Rank IC

    Returns:
        DataFrame with columns: factor, IC_mean, IC_std, IC_IR, signal_quality
    """
    from factor_builder import compute_price_factors, fill_na, winsorize
    from nlp_processor import generate_mock_sentiment

    sentiment = generate_mock_sentiment(prices)

    factor_dict = compute_price_factors(
        prices, opens, highs, lows, volumes, returns, north_flow)

    # NLP 也作为一个因子加入
    factor_dict['nlp_sentiment'] = sentiment

    # 基本面因子
    if basics is not None:
        for fname, fmat in basics.items():
            factor_dict[f'fund_{fname}'] = fmat
            logger.info(f'  fund_{fname}: appended to factor dict')

    # 跨域交叉因子（基本面 × 量价）
    from config import CROSS_DOMAIN_FACTORS
    for cross_name, (f1_name, f2_name) in CROSS_DOMAIN_FACTORS.items():
        if f1_name in factor_dict and f2_name in factor_dict:
            factor_dict[cross_name] = factor_dict[f1_name] * factor_dict[f2_name]
            logger.info(f'  {cross_name}: appended')

    factor_dict = fill_na(factor_dict)

    if recent_days:
        for k in factor_dict:
            factor_dict[k] = factor_dict[k].iloc[-recent_days:]

    # Label: 未来 5 日收益率
    from config import FORWARD_RETURN_DAYS
    y = prices.shift(-FORWARD_RETURN_DAYS) / prices - 1.0
    if recent_days:
        y = y.iloc[-recent_days:]

    results = []

    for name, df in factor_dict.items():
        ic_daily = []
        # Align y with factor data (same dates, same stocks)
        common_dates = df.index.intersection(y.index)
        common_stocks = df.columns.intersection(y.columns)
        if len(common_dates) < 10 or len(common_stocks) < 3:
            continue
        df_aligned = df.loc[common_dates, common_stocks]
        y_aligned = y.loc[common_dates, common_stocks]

        for t in range(len(df_aligned)):
            x = df_aligned.iloc[t].dropna()
            yt = y_aligned.iloc[t].dropna()
            common = x.index.intersection(yt.index)
            if len(common) < 5:
                continue
            try:
                ic, _ = spearmanr(x[common], yt[common])
                if not np.isnan(ic):
                    ic_daily.append(ic)
            except Exception:
                pass

        if len(ic_daily) < 10:
            results.append({
                'factor': name, 'IC_mean': 0, 'IC_std': 0,
                'IC_IR': 0, 'n_days': 0, 'quality': 'INSUFFICIENT'
            })
            continue

        ic_arr = np.array(ic_daily)
        ic_mean = ic_arr.mean()
        ic_std = ic_arr.std()
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0

        if ic_ir > 0.3:
            quality = '★★★★★'
        elif ic_ir > 0.15:
            quality = '★★★★'
        elif ic_ir > 0.05:
            quality = '★★★'
        elif ic_ir > 0.02:
            quality = '★★'
        elif ic_ir > 0:
            quality = '★'
        else:
            quality = 'NOISE'

        results.append({
            'factor': name, 'IC_mean': abs(ic_mean),
            'IC_std': ic_std, 'IC_IR': abs(ic_ir),
            'n_days': len(ic_daily), 'quality': quality,
        })

    df = pd.DataFrame(results).sort_values('IC_mean', ascending=False)
    return df


if __name__ == '__main__':
    quick = '--quick' in sys.argv

    from data_loader import load_ohlcv
    data = load_ohlcv(force_download=False)

    north_flow = None
    try:
        from data_loader import load_north_flow
        north_flow = load_north_flow()
    except Exception:
        pass

    basics = None
    try:
        from fundamental_loader import get_all_fundamental_factors
        from config import STOCKS
        basics = get_all_fundamental_factors(STOCKS, data['close'].index)
        if basics is not None:
            logger.info(f'Fundamentals loaded: {len(basics)} factor types')
    except Exception:
        logger.warning('Fundamentals not available, skipping')

    recent = 60 if quick else None
    if quick:
        logger.info('Quick mode: last 60 days')

    df = analyze_factors(
        data['close'], data['open'], data['high'], data['low'],
        data['volume'], data['return'], north_flow, basics, recent_days=recent)

    print('\n' + '=' * 72)
    print('  FACTOR IC ANALYSIS' + (' (recent 60d)' if quick else ''))
    print('=' * 72)
    print(f'  {"Factor":<20s} {"IC|mean":>8s} {"IC|std":>8s} '
          f'{"IC_IR":>7s}  {"Quality"}')
    print('  ' + '-' * 62)
    for _, row in df.iterrows():
        print(f'  {row["factor"]:<20s} {row["IC_mean"]:>8.4f} '
              f'{row["IC_std"]:>8.4f} {row["IC_IR"]:>7.4f}  '
              f'{row["quality"]}')

    noise = df[df['IC_IR'] < 0.02]['factor'].tolist()
    if noise:
        print(f'\n  [WARN] 建议淘汰 (IC_IR < 0.02): {noise}')

    keep = df[df['IC_IR'] >= 0.02]['factor'].tolist()
    print(f'  [OK] 建议保留 ({len(keep)} 个): {keep}')
    print('=' * 72)
