"""宏观/市场状态因子模块

提供:
1. 市场 Beta (60d): 个股对等权市场组合的敏感度
2. 市场波动率 (20d): 等权指数波动率 (VIX 代理)
3. 行业动量 (20d): 个股所属行业的等权收益率
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger('macro_loader')


def compute_market_beta(returns, window=60):
    """个股市场 Beta: 对等权市场日收益率的滚动回归系数

    Parameters
    ----------
    returns : (T × N) DataFrame 日收益率
    window : 滚动窗口（交易日）

    Returns
    -------
    beta : (T × N) DataFrame
    """
    mkt_ret = returns.mean(axis=1)  # 等权市场组合
    # Vectorized beta: rolling cov(stock, market) / rolling var(market)
    cov = returns.rolling(window).cov(pd.DataFrame({'mkt': mkt_ret}).reindex(returns.index))
    # cov returns a MultiIndex DataFrame; extract per-stock cov with mkt
    var_mkt = mkt_ret.rolling(window).var()
    beta = pd.DataFrame(index=returns.index, columns=returns.columns)
    for col in returns.columns:
        stock_mkt_cov = returns[col].rolling(window).cov(mkt_ret)
        beta[col] = stock_mkt_cov / var_mkt.replace(0, np.nan)
    beta = beta.replace([np.inf, -np.inf], np.nan)
    logger.info(f'  market_beta_{window}d: computed')
    return beta


def compute_market_volatility(returns, window=20):
    """市场波动率代理 (VIX 代理): 等权市场日收益率的年化波动率

    Parameters
    ----------
    returns : (T × N) DataFrame
    window : 滚动窗口

    Returns
    -------
    mkt_vol : (T × N) DataFrame (跨股票同一值，便于和个股因子对齐)
    """
    mkt_ret = returns.mean(axis=1)
    vol = mkt_ret.rolling(window).std() * np.sqrt(252)
    # Broadcast to same shape as returns
    mkt_vol = pd.DataFrame(
        np.tile(vol.values.reshape(-1, 1), (1, returns.shape[1])),
        index=returns.index, columns=returns.columns)
    logger.info(f'  market_volatility_{window}d: computed')
    return mkt_vol


def compute_industry_momentum(prices, industry_map, window=20):
    """行业动量: 个股所属行业的等权 20 日收益率

    Parameters
    ----------
    prices : (T × N) DataFrame 收盘价
    industry_map : dict {code: industry_name}
    window : 回看窗口

    Returns
    -------
    ind_mom : (T × N) DataFrame
    """
    returns = prices.pct_change()
    industries = {}
    for code, ind in industry_map.items():
        if code not in returns.columns:
            continue
        industries.setdefault(ind, []).append(code)

    ind_mom = pd.DataFrame(index=returns.index, columns=returns.columns, dtype=float)
    for ind_name, stocks in industries.items():
        valid_stocks = [s for s in stocks if s in returns.columns]
        if len(valid_stocks) < 2:
            continue
        ind_ret = returns[valid_stocks].mean(axis=1)
        ind_ret_20d = ind_ret.rolling(window).mean() * window
        for s in valid_stocks:
            ind_mom[s] = ind_ret_20d

    logger.info(f'  industry_momentum_{window}d: {len(industries)} industries')
    return ind_mom


def build_macro_factors(prices, returns, industry_map=None):
    """主入口: 计算所有宏观/市场状态因子

    Parameters
    ----------
    prices : (T × N) DataFrame
    returns : (T × N) DataFrame
    industry_map : dict {code: industry_name} or None

    Returns
    -------
    dict of {factor_name: (T × N) DataFrame}
    """
    if industry_map is None:
        from utils.industry_mapper import get_industry_map
        ind_data = get_industry_map()
        industry_map = ind_data.get('map', {})

    factors = {}
    factors['market_beta_60d'] = compute_market_beta(returns, window=60)
    factors['market_vol_20d'] = compute_market_volatility(returns, window=20)

    if industry_map:
        factors['industry_mom_20d'] = compute_industry_momentum(
            prices, industry_map, window=20)

    logger.info(f'Macro factors built: {list(factors.keys())}')
    return factors
