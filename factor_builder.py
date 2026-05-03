"""ML多因子选股系统 —— 因子工程模块

1. 从 OHLCV + Returns 计算传统量价因子
2. 与 NLP 情感因子拼接
3. 去极值（Winsorization） + 标准化（Z-score cross-sectional）
4. 对齐标签（label = 未来 N 日收益率）
"""

import logging
import numpy as np
import pandas as pd
from config import PRICE_FACTORS, NLP_ENABLED, FORWARD_RETURN_DAYS, VOL_ADJUSTED_LABEL

logger = logging.getLogger('factor_builder')

# ============================================================
# 传统量价因子计算（全部向量化，T × N wide format）
# ============================================================


def _rolling_return(prices, window):
    """滚动收益率"""
    return prices.pct_change(window)


def _ma_bias(prices, ma_window):
    """均线乖离率: close/MA - 1"""
    ma = prices.rolling(ma_window).mean()
    return prices / ma - 1.0


def _rolling_volatility(returns, window):
    """滚动波动率（年化）"""
    return returns.rolling(window).std() * np.sqrt(252)


def _rolling_rsi(prices, window):
    """RSI 指标 (0-100)"""
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _rolling_maxdd(prices, window):
    """滚动窗口内最大回撤（负值，越负回撤越大）"""
    rolling_max = prices.rolling(window).max()
    drawdown = prices / rolling_max - 1.0
    return drawdown.rolling(window).min()


def _rolling_turnover(volumes, window):
    """滚动成交量均值（作为换手率代理，因为总股本数据获取不便）"""
    return volumes.rolling(window).mean()


def _hl_ratio(highs, lows, closes, window):
    """(high - low) / close 的滚动均值"""
    spread = (highs - lows) / closes
    return spread.rolling(window).mean()


def _volume_ratio(volumes, short_window=5, long_window=20):
    """量比: 短期均量 / 长期均量"""
    return volumes.rolling(short_window).mean() / volumes.rolling(long_window).mean()


def _roc(prices, window):
    """Rate of Change: (close - close[window]) / close[window]"""
    return prices.pct_change(window)


def _bb_width(prices, window):
    """Bollinger Band width: (upper - lower) / middle"""
    ma = prices.rolling(window).mean()
    std = prices.rolling(window).std()
    upper = ma + 2 * std
    lower = ma - 2 * std
    return (upper - lower) / ma


def _atr_pct(highs, lows, closes, window):
    """ATR / close"""
    tr = np.maximum(highs - lows,
                    np.maximum(abs(highs - closes.shift()),
                               abs(lows - closes.shift())))
    atr = tr.rolling(window).mean()
    return atr / closes


def _williams_r(highs, lows, closes, window):
    """Williams %R (0 to -100 range, then shifted to [-100, 0])"""
    hh = highs.rolling(window).max()
    ll = lows.rolling(window).min()
    return (hh - closes) / (hh - ll) * -100


def _stoch_k(highs, lows, closes, window):
    """Stochastic %K (0-100)"""
    hh = highs.rolling(window).max()
    ll = lows.rolling(window).min()
    return (closes - ll) / (hh - ll) * 100


def _adx(highs, lows, closes, window):
    """ADX — Average Directional Index (pure pandas, no numpy shape issues)"""
    up = highs.diff()
    down = -lows.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr_hl = (highs - lows).to_numpy()
    tr_hc = (highs - closes.shift()).abs().to_numpy()
    tr_lc = (lows - closes.shift()).abs().to_numpy()
    tr_arr = np.maximum(np.maximum(tr_hl, tr_hc), tr_lc)
    tr = pd.DataFrame(tr_arr, index=closes.index, columns=closes.columns)
    atr = tr.rolling(window).mean()
    plus_di = plus_dm.rolling(window).mean().div(atr.replace(0, np.nan)) * 100
    minus_di = minus_dm.rolling(window).mean().div(atr.replace(0, np.nan)) * 100
    dx = (plus_di - minus_di).abs().div(plus_di + minus_di.replace(0, np.nan)) * 100
    return dx.rolling(window).mean()


def _aroon(highs, lows, window, direction='up'):
    """Aroon indicator (vectorized)"""
    if direction == 'up':
        idx = highs.rolling(window).apply(lambda x: np.argmax(x), raw=True)
    else:
        idx = lows.rolling(window).apply(lambda x: np.argmin(x), raw=True)
    days_since = window - 1 - idx
    return (window - days_since) / window * 100


def _rolling_skew(returns, window):
    """滚动偏度"""
    return returns.rolling(window).skew()


def _rolling_kurt(returns, window):
    """滚动峰度"""
    return returns.rolling(window).kurt()


def _amihud_iliq(returns, volumes, window):
    """Amihud 非流动性指标: mean(|return| / volume) over window"""
    illiq = returns.abs() / volumes.replace(0, np.nan)
    return illiq.rolling(window).mean()


def _north_flow_factor(north_flow, name, window):
    """北向资金净流量因子"""
    if 'accel' in name:
        f5 = north_flow.rolling(5).sum()
        f20 = north_flow.rolling(20).sum()
        return f5 - f20
    return north_flow.rolling(window).sum()


def _north_holding_factor(north_flow, name):
    """北向持仓占比因子（需要单独加载 hold_pct 数据）"""
    return north_flow  # 直接用原始值（已经是持仓占比）


def compute_price_factors(prices, opens, highs, lows, volumes, returns,
                         north_flow=None):
    """计算所有传统量价因子（支持 lag 和 cross 参数）"""
    factors = {}
    logger.info('Computing price factors ...')

    cross_tasks = []  # 推迟处理的交叉因子

    for name, cfg in PRICE_FACTORS.items():
        w = cfg.get('window', None)
        mw = cfg.get('ma_window', None)
        lag = cfg.get('lag', None)
        cross_pair = cfg.get('cross', None)
        ftype = cfg.get('type', None)

        # 交叉因子：记录任务，等基础因子算完再处理
        if cross_pair:
            cross_tasks.append((name, cross_pair))
            continue

        if name.startswith('ret_') or name.startswith('roc_'):
            val = _rolling_return(prices, w)
        elif name.startswith('ma_bias_'):
            val = _ma_bias(prices, mw)
        elif name.startswith('vol_'):
            val = _rolling_volatility(returns, w)
        elif name.startswith('rsi_'):
            val = _rolling_rsi(prices, w)
        elif name.startswith('turnover_amount_'):
            # 成交额 = volume * price 的滚动均值（A股流动性代理）
            amount = volumes * prices
            val = amount.rolling(w).mean()
        elif name.startswith('turnover_'):
            val = _rolling_turnover(volumes, w)
        elif name.startswith('log_price'):
            # 对数市值代理：log(收盘价)，A股中市值效应显著
            val = np.log(prices.replace(0, np.nan))
        elif name.startswith('hl_ratio_'):
            val = _hl_ratio(highs, lows, prices, w)
        elif name.startswith('volume_ratio_'):
            val = _volume_ratio(volumes, short_window=5, long_window=20)
        elif name.startswith('atr_pct_'):
            val = _atr_pct(highs, lows, prices, w)
        elif name.startswith('williams_r_'):
            val = _williams_r(highs, lows, prices, w)
        elif name.startswith('stoch_k_'):
            val = _stoch_k(highs, lows, prices, w)
        elif name.startswith('adx_'):
            val = _adx(highs, lows, prices, w)
        elif name.startswith('skew_'):
            val = _rolling_skew(returns, w)
        elif name.startswith('kurt_'):
            val = _rolling_kurt(returns, w)
        elif name.startswith('amihud_'):
            val = _amihud_iliq(returns, volumes, w)
        elif name.startswith('aroon_up_'):
            val = _aroon(highs, lows, w, direction='up')
        elif name.startswith('north_flow_') and north_flow is not None:
            val = _north_flow_factor(north_flow, name, w)
        elif name.startswith('north_holding_') and north_flow is not None:
            val = _north_holding_factor(north_flow, name)
        else:
            continue

        # Apply lag: shift(-lag) to make it a "past signal"
        if lag and val is not None:
            val = val.shift(lag)

        factors[name] = val
        logger.info(f'  {name}: mean={val.mean().mean():.4f}')

    # Second pass: cross factors
    for cross_name, (f1_name, f2_name) in cross_tasks:
        if f1_name in factors and f2_name in factors:
            factors[cross_name] = factors[f1_name] * factors[f2_name]
            logger.info(f'  {cross_name}: mean={factors[cross_name].mean().mean():.4f}')

    # Zero-OHLC guard: 对缺失开/高/低数据的股票，将其 HLC 依赖因子的值设为 NaN
    hlc_factors = {'stoch_k_14', 'adx_14', 'aroon_up_25', 'atr_pct_14',
                   'hl_ratio_20'}
    if opens is not None and highs is not None and lows is not None:
        zero_hlc = set()
        for col in opens.columns:
            if opens[col].sum() == 0 or highs[col].sum() == 0 or lows[col].sum() == 0:
                zero_hlc.add(col)
        if zero_hlc:
            for name in hlc_factors & set(factors):
                factors[name] = factors[name].copy()
                for col in zero_hlc & set(factors[name].columns):
                    factors[name][col] = np.nan
            logger.info(f'  Zero-HLC guard: {len(zero_hlc)} stocks with HLC '
                        f'factors set to NaN')

    return factors


# ============================================================
# 数据清洗：缺失值 + 去极值
# ============================================================


def fill_na(factor_dict):
    """缺失值处理：纵向（股票内）前向填充 -> 横向（截面内）均值填充"""
    for name in factor_dict:
        df = factor_dict[name]
        # 股票内 ffill（同一只股票连续缺失用前值填充）
        df = df.ffill()
        # 如果最前面几行仍为 NaN（rolling 窗口期不足），用截面均值填充
        df = df.fillna(df.mean(axis=1), axis=0)
        # 极端情况：截面均值也 NaN → 填 0
        df = df.fillna(0.0)
        factor_dict[name] = df
    return factor_dict


def winsorize(factor_dict, lower=0.01, upper=0.99):
    """截面去极值：全局分位数 clip"""
    for name in factor_dict:
        df = factor_dict[name]
        arr = df.values.flatten()
        arr = arr[~np.isnan(arr)]
        if len(arr) < 10:
            continue
        lo = float(np.quantile(arr, lower))
        hi = float(np.quantile(arr, upper))
        if lo < hi:
            factor_dict[name] = df.clip(lower=lo, upper=hi)
    return factor_dict


def zscore_cross_sectional(factor_dict):
    """截面 Z-score 标准化（每期 mean=0, std=1）"""
    for name in factor_dict:
        df = factor_dict[name]
        mu = df.mean(axis=1)
        sigma = df.std(axis=1).replace(0, 1.0)
        factor_dict[name] = df.sub(mu, axis=0).div(sigma, axis=0)
    return factor_dict


def zscore_industry_neutral(factor_dict):
    """行业中性化 Z-score: 按申万行业分组标准化，消除跨行业不可比偏差"""
    from utils.industry_mapper import get_industry_map
    industry = get_industry_map()
    groups = industry.get('groups', {})

    for name in factor_dict:
        df = factor_dict[name]
        df_new = pd.DataFrame(index=df.index, columns=df.columns)
        for ind_name, stocks in groups.items():
            cols = [s for s in stocks if s in df.columns]
            if len(cols) < 3:
                continue
            sub = df[cols]
            mu = sub.mean(axis=1)
            sigma = sub.std(axis=1).replace(0, 1.0)
            df_new[cols] = sub.sub(mu, axis=0).div(sigma, axis=0)
        df_new = df_new.fillna(df_new.mean(axis=1), axis=0).fillna(0.0)
        factor_dict[name] = df_new
    return factor_dict


# ═══════════════════════════════════════════════
# 市值中性化
# ═══════════════════════════════════════════════


def neutralize_market_cap(factor_dict, market_cap):
    """市值中性化: 每期截面 OLS 回归, 取残差

    对每个因子在每个时间截面: factor ~ log(market_cap) + intercept
    残差 = 中性化后的因子值。numpy lstsq 实现。

    Args:
        factor_dict: dict of (T × N) DataFrames
        market_cap: (T × N) DataFrame, 每日市值

    Returns:
        factor_dict with residuals replacing original values
    """
    common_stocks = list(set.intersection(
        set(market_cap.columns),
        *[set(df.columns) for df in factor_dict.values()]
    ))
    if len(common_stocks) < 10:
        logger.warning(f'Too few stocks ({len(common_stocks)}) for market cap neutralization')
        return factor_dict

    log_mcap = np.log(market_cap[common_stocks].replace(0, np.nan))

    for name, df in factor_dict.items():
        df_a = df[common_stocks]  # (T × N) DataFrame
        # Align dates: use intersection of date indices
        common_dates = df_a.index.intersection(log_mcap.index)
        if len(common_dates) < 10:
            continue

        df_a = df_a.loc[common_dates]
        mc_a = log_mcap.loc[common_dates]
        n_dates = len(common_dates)
        n_stocks = len(common_stocks)

        # Design matrix [1, log_mcap] per date
        design = np.ones((n_dates, n_stocks, 2), dtype=np.float64)
        design[:, :, 1] = mc_a.values

        arr = df_a.values.astype(np.float64)
        out = np.full_like(arr, np.nan)

        for t in range(n_dates):
            y = arr[t]
            X = design[t]
            valid = ~(np.isnan(y) | np.isnan(X[:, 1]))
            if valid.sum() < 20:
                out[t] = y
                continue
            Xv = X[valid]
            yv = y[valid]
            try:
                beta, _, _, _ = np.linalg.lstsq(Xv, yv, rcond=None)
                out[t, valid] = yv - Xv @ beta
            except Exception:
                out[t] = y

        factor_dict[name] = pd.DataFrame(out, index=common_dates, columns=common_stocks)

    return factor_dict


# ============================================================
# 拼接与标签生成
# ============================================================


def build_features(prices, opens, highs, lows, volumes, returns,
                   sentiment=None, north_flow=None, fundamentals=None,
                   market_cap=None):
    """主入口：构建完整的特征矩阵 + 标签

    Parameters
    ----------
    prices, opens, highs, lows, volumes, returns : (T × N) DataFrame
    sentiment : (T × N) DataFrame or None
    north_flow : (T × N) DataFrame or None
    fundamentals : dict of (T × N) DataFrames or None (基本面因子)

    Returns
    -------
    X : (M × F) DataFrame
    y : (M,) Series
    feature_cols : list of str
    """
    factor_dict = compute_price_factors(prices, opens, highs, lows,
                                        volumes, returns, north_flow)

    if NLP_ENABLED and sentiment is not None:
        factor_dict['nlp_sentiment'] = sentiment
        logger.info('  nlp_sentiment: appended')

    factor_dict = fill_na(factor_dict)
    factor_dict = winsorize(factor_dict)
    factor_dict = zscore_industry_neutral(factor_dict)

    # ── 行业哑变量 (One-Hot) ──
    from utils.industry_mapper import get_industry_map
    ind_data = get_industry_map()
    code_to_ind = ind_data.get('map', {})
    # 取 Top 15 行业（按股票数量），其余归入 "其他"
    ind_counts = pd.Series(list(code_to_ind.values())).value_counts()
    top_inds = ind_counts.head(15).index.tolist()

    stocks = prices.columns.tolist()
    T = len(prices)
    for ind_name in top_inds:
        col_name = f'ind_{ind_name[:8]}'  # 截断行业名防过长
        # 创建 (T × N) 矩阵: 属于该行业则为 1
        mask = pd.DataFrame(0.0, index=prices.index, columns=stocks)
        for sym in stocks:
            if code_to_ind.get(sym, '') == ind_name:
                mask[sym] = 1.0
        factor_dict[col_name] = mask
        logger.info(f'  industry dummy: {col_name} ({ind_counts.get(ind_name, 0)} stocks)')

    # ── 基本面因子（从 fundamental_loader 获取，日频）──
    if fundamentals:
        for fname, fmat in fundamentals.items():
            if fmat.shape[0] == len(prices):
                factor_dict[f'fund_{fname}'] = fmat
                logger.info(f'  fundamental: fund_{fname} appended')

    # ── 跨域交叉因子（基本面 × 量价）──
    from config import CROSS_DOMAIN_FACTORS
    for cross_name, (f1_name, f2_name) in CROSS_DOMAIN_FACTORS.items():
        if f1_name in factor_dict and f2_name in factor_dict:
            factor_dict[cross_name] = factor_dict[f1_name] * factor_dict[f2_name]
            logger.info(f'  cross_domain: {cross_name} appended')

    # ── 宏观/市场状态因子 ──
    from config import MACRO_ENABLED
    if MACRO_ENABLED:
        try:
            from macro_loader import build_macro_factors
            macro_factors = build_macro_factors(prices, returns)
            for mname, mmat in macro_factors.items():
                factor_dict[mname] = mmat
                logger.info(f'  macro: {mname} appended')
        except Exception as e:
            logger.warning(f'  macro factors skipped: {e}')

    # 拼接所有因子 → 宽表 → stacked 长表
    stacked_list = []
    for name, df in factor_dict.items():
        s = df.stack()
        s.name = name
        stacked_list.append(s)

    X = pd.concat(stacked_list, axis=1)
    feature_cols = list(X.columns)
    X.index.names = ['date', 'stock']

    # 标签：未来 N 日收益率（关键！必须 shift(-N) 防止数据穿越）
    y = prices.shift(-FORWARD_RETURN_DAYS) / prices - 1.0
    if VOL_ADJUSTED_LABEL:
        # 波动率调整：除以回望 20 日波动率，得到"单位风险收益"
        trailing_vol = returns.rolling(20).std() * np.sqrt(252)
        trailing_vol = trailing_vol.replace(0, np.nan)
        y = y / trailing_vol
    y = y.stack()
    y.name = 'label'
    y.index.names = ['date', 'stock']

    # 对齐 X 和 y（取交集）
    common_idx = X.index.intersection(y.index)
    X = X.loc[common_idx]
    y = y.loc[common_idx]

    # 去除含 Inf 的行
    X = X.astype(float).fillna(0.0)
    mask = ~np.isinf(X).any(axis=1)
    X = X[mask]
    y = y[mask]

    # ── 市值中性化（在行业中性化之后、行业哑变量之前）──
    if market_cap is not None:
        factor_dict = neutralize_market_cap(factor_dict, market_cap)
        logger.info('  market_cap neutralization applied')

    logger.info(f'Feature matrix: X={X.shape}, y={len(y)}, '
                f'features={feature_cols}')
    logger.info(f'Label stats: mean={y.mean():.4f}, std={y.std():.4f}, '
                f'min={y.min():.4f}, max={y.max():.4f}')

    return X, y, feature_cols
