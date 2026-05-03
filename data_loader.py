"""ML多因子选股系统 —— 数据加载模块

使用 Baostock 下载 A 股日线数据，并通过 Pandas 做清洗、对齐、缓存。
"""

import os
import logging
import numpy as np
import pandas as pd
from config import STOCKS, START_DATE, END_DATE, CACHE_DIR

logging.basicConfig(level=logging.INFO, format='[%(name)s] %(message)s')
logger = logging.getLogger('data_loader')


def _baostock_code(symbol):
    """A 股代码 → Baostock 代码格式"""
    from config import normalize_code
    symbol = normalize_code(symbol)
    if symbol.startswith(('0', '3', '1')):
        return f'sz.{symbol}'
    if symbol.startswith(('6', '688')):
        return f'sh.{symbol}'
    raise ValueError(f'Unknown code format: {symbol}')


def download_raw(stocks, start, end):
    """Baostock 批量下载日线 OHLCV → dict of DataFrame"""
    import baostock as bs

    bs.login()
    result = {}
    total = len(stocks)

    for i, sym in enumerate(stocks):
        try:
            code = _baostock_code(sym)
            rs = bs.query_history_k_data_plus(
                code,
                'date,open,high,low,close,volume',
                start_date=start, end_date=end,
                frequency='d', adjustflag='2',
            )
            rows = []
            while (rs.error_code == '0') and rs.next():
                rows.append(rs.get_row_data())

            if not rows:
                logger.warning(f'{sym}: 0 rows returned, skipping')
                continue

            df = pd.DataFrame(rows, columns=['date', 'open', 'high', 'low', 'close', 'volume'])
            for c in ['open', 'high', 'low', 'close', 'volume']:
                df[c] = pd.to_numeric(df[c], errors='coerce')
            df['date'] = pd.to_datetime(df['date'])
            df = df.dropna().set_index('date').sort_index()
            result[sym] = df

        except Exception as e:
            logger.warning(f'{sym}: download failed – {e}')

        if (i + 1) % 5 == 0:
            logger.info(f'  {i+1}/{total} downloaded, {len(result)} valid')

    bs.logout()
    logger.info(f'Download complete: {len(result)}/{total} stocks')
    return result


def build_panel(raw_data):
    """将 dict of DataFrame 合并为统一 MultiIndex 面板

    Returns
    -------
    prices  : (T × N) DataFrame 收盘价
    opens   : (T × N) DataFrame 开盘价
    highs   : (T × N) DataFrame 最高价
    lows    : (T × N) DataFrame 最低价
    volumes : (T × N) DataFrame 成交量
    """
    fields = ['open', 'high', 'low', 'close', 'volume']
    panels = {}

    for f in fields:
        dfs = []
        for sym, df in raw_data.items():
            s = df[[f]].rename(columns={f: sym})
            dfs.append(s)
        panel = pd.concat(dfs, axis=1).sort_index()
        panels[f] = panel

    logger.info(f'Panel: {panels["close"].shape[0]} days × '
                f'{panels["close"].shape[1]} stocks')
    return (panels['close'], panels['open'], panels['high'],
            panels['low'], panels['volume'])


def clean_panel(prices, volumes, min_coverage=0.8):
    """清洗面板：前向填充缺失，丢弃覆盖率过低的股票

    Parameters
    ----------
    prices, volumes : DataFrame
    min_coverage : float
        股票非 NaN 天数占比低于此值则丢弃

    Returns
    -------
    prices_clean, volumes_clean : DataFrame
    """
    coverage = prices.count() / len(prices)
    keep_stocks = coverage[coverage >= min_coverage].index.tolist()
    dropped = coverage[coverage < min_coverage].index.tolist()

    if dropped:
        logger.info(f'Dropping low-coverage stocks (<{min_coverage:.0%}): '
                    f'{dropped}')

    prices_c = prices[keep_stocks].ffill().dropna()
    volumes_c = volumes[keep_stocks].ffill().dropna()

    common_idx = prices_c.index.intersection(volumes_c.index)
    prices_c = prices_c.loc[common_idx]
    volumes_c = volumes_c.loc[common_idx]

    logger.info(f'After cleaning: {prices_c.shape[0]} days × '
                f'{prices_c.shape[1]} stocks')
    return prices_c, volumes_c


def compute_returns(prices):
    """计算日收益率矩阵 (T × N)"""
    rets = prices.pct_change()
    rets.iloc[0] = 0.0
    return rets


def save_cache(prices, volumes, returns, opens=None, highs=None, lows=None):
    """保存清洗后数据到 CSV 缓存"""
    os.makedirs(CACHE_DIR, exist_ok=True)
    prices.to_csv(f'{CACHE_DIR}/prices.csv')
    volumes.to_csv(f'{CACHE_DIR}/volumes.csv')
    returns.to_csv(f'{CACHE_DIR}/returns.csv')
    if opens is not None:
        opens.to_csv(f'{CACHE_DIR}/opens.csv')
    if highs is not None:
        highs.to_csv(f'{CACHE_DIR}/highs.csv')
    if lows is not None:
        lows.to_csv(f'{CACHE_DIR}/lows.csv')
    logger.info(f'Cache saved to {CACHE_DIR}/')


def load_cache():
    """从 CSV 缓存加载数据（带完整性校验）"""
    if not os.path.exists(f'{CACHE_DIR}/prices.csv'):
        return None
    prices = pd.read_csv(f'{CACHE_DIR}/prices.csv', index_col=0, parse_dates=True)
    volumes = pd.read_csv(f'{CACHE_DIR}/volumes.csv', index_col=0, parse_dates=True)
    returns = pd.read_csv(f'{CACHE_DIR}/returns.csv', index_col=0, parse_dates=True)
    # 完整性校验：缓存损坏或为空时返回 None，触发重新下载
    if prices.shape[0] < 50 or prices.shape[1] < 20:
        logger.warning(f'Cache corrupted (shape={prices.shape}), forcing re-download')
        return None
    logger.info(f'Loaded from cache: {prices.shape[0]} days × '
                f'{prices.shape[1]} stocks')
    return prices, volumes, returns


def load_ohlcv(force_download=False):
    """主入口：加载（或下载）全量 OHLCV 数据

    Returns
    -------
    data : dict[str, DataFrame]
        {'close': prices, 'open': opens, 'high': highs,
         'low': lows, 'volume': volumes, 'return': returns}
    """
    if not force_download:
        cached = load_cache()
        if cached is not None:
            prices, volumes, returns = cached
            opens = (pd.read_csv(f'{CACHE_DIR}/opens.csv', index_col=0, parse_dates=True)
                     if os.path.exists(f'{CACHE_DIR}/opens.csv') else None)
            highs = (pd.read_csv(f'{CACHE_DIR}/highs.csv', index_col=0, parse_dates=True)
                     if os.path.exists(f'{CACHE_DIR}/highs.csv') else None)
            lows = (pd.read_csv(f'{CACHE_DIR}/lows.csv', index_col=0, parse_dates=True)
                     if os.path.exists(f'{CACHE_DIR}/lows.csv') else None)
            return {'close': prices, 'open': opens, 'high': highs,
                    'low': lows, 'volume': volumes, 'return': returns}

    logger.info('Downloading fresh data from Baostock ...')
    raw = download_raw(STOCKS, START_DATE, END_DATE)
    if not raw:
        raise RuntimeError('No data downloaded. Check network and stock codes.')

    prices, opens, highs, lows, volumes = build_panel(raw)
    prices, volumes = clean_panel(prices, volumes)
    # 对齐 opens/highs/lows 到筛选后的股票和日期
    keep_stocks = prices.columns.tolist()
    opens = opens[keep_stocks].loc[prices.index]
    highs = highs[keep_stocks].loc[prices.index]
    lows = lows[keep_stocks].loc[prices.index]
    returns = compute_returns(prices)
    save_cache(prices, volumes, returns, opens, highs, lows)

    return {'close': prices, 'open': opens, 'high': highs,
            'low': lows, 'volume': volumes, 'return': returns}


def load_data(force_download=False):
    """主入口：加载（或下载）收盘价 + 成交量 + 收益率（向后兼容）

    Returns
    -------
    prices  : (T × N) DataFrame 收盘价
    volumes : (T × N) DataFrame 成交量
    returns : (T × N) DataFrame 日收益率
    """
    data = load_ohlcv(force_download)
    return data['close'], data['volume'], data['return']


def load_north_flow(symbols=None, cache_dir=None):
    """加载北向资金每日流量数据 (AKShare + CSV 缓存)

    Returns: (T × N) DataFrame, north_flow (元/日)
    """
    import os
    if cache_dir is None:
        from config import CACHE_DIR
        cache_dir = CACHE_DIR
    if symbols is None:
        from config import STOCKS
        symbols = STOCKS

    cache_path = os.path.join(cache_dir, 'north_flow.csv')
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        exist = [s for s in df.columns.tolist() if not s.startswith('hold_')]
        needed = [s for s in symbols if s not in exist]
        if not needed:
            logger.info(f'North flow loaded from cache: {df.shape}')
            return df
    else:
        df = pd.DataFrame()
        needed = list(symbols)

    if needed:
        logger.info(f'Downloading north flow for {len(needed)} stocks ...')
    for i, sym in enumerate(needed):
        try:
            import akshare as ak
            raw = ak.stock_hsgt_individual_em(symbol=sym)
            if raw is None or raw.empty:
                continue
            cols = list(raw.columns)
            raw = raw.rename(columns={
                cols[0]: 'date',
                cols[7]: 'flow',
            })
            raw['date'] = pd.to_datetime(raw['date'])
            raw = raw.set_index('date').sort_index()
            flow = raw['flow'].rename(sym).to_frame()
            flow = flow[~flow.index.duplicated(keep='last')]
            if df.empty:
                df = flow
            else:
                df = df.join(flow, how='outer')
        except Exception:
            pass
        if (i + 1) % 30 == 0:
            logger.info(f'  {i+1}/{len(needed)} north flow loaded')

    df = df.fillna(0.0).sort_index()
    df.to_csv(cache_path)
    logger.info(f'North flow data: {df.shape[0]} days x {df.shape[1]} stocks')
    return df


def update_cache():
    """增量更新缓存：只下载上次缓存日期至今的新数据

    检查 prices.csv 中的最后日期，从该日期次日开始下载。
    适用于每日定时任务（如模拟交易收盘后自动更新）。
    """
    cache_prices = os.path.join(CACHE_DIR, 'prices.csv')
    if not os.path.exists(cache_prices):
        logger.info('No existing cache found, doing full download')
        return load_ohlcv(force_download=True)

    prices = pd.read_csv(cache_prices, index_col=0, parse_dates=True)
    if prices.shape[0] < 50 or prices.shape[1] < 20:
        logger.warning('Cache corrupted, doing full download')
        return load_ohlcv(force_download=True)

    last_date = prices.index.max()
    today = pd.Timestamp.now().normalize()

    if last_date >= today:
        logger.info(f'Cache up to date (last: {last_date.date()})')
        return load_ohlcv(force_download=False)

    from datetime import timedelta
    new_start = (last_date + timedelta(days=1)).strftime('%Y-%m-%d')
    new_end = today.strftime('%Y-%m-%d')

    logger.info(f'Incremental update: {new_start} → {new_end} '
                f'({(today - last_date).days} days)')

    raw_new = download_raw(STOCKS, new_start, new_end)
    if not raw_new:
        logger.info('No new data available')
        return load_ohlcv(force_download=False)

    # Merge new data with existing
    raw_existing = {}
    for sym in STOCKS:
        existing_path = os.path.join(CACHE_DIR, f'{sym}_raw.csv')
        if os.path.exists(existing_path):
            df_existing = pd.read_csv(existing_path, index_col=0, parse_dates=True)
            if sym in raw_new:
                df_merged = pd.concat([df_existing, raw_new[sym]])
                df_merged = df_merged[~df_merged.index.duplicated(keep='last')].sort_index()
                raw_existing[sym] = df_merged
            else:
                raw_existing[sym] = df_existing
        elif sym in raw_new:
            raw_existing[sym] = raw_new[sym]

    if not raw_existing:
        logger.info('No stocks to update')
        return load_ohlcv(force_download=False)

    # Rebuild full panel and save
    prices, opens, highs, lows, volumes = build_panel(raw_existing)
    prices, volumes = clean_panel(prices, volumes)
    keep_stocks = prices.columns.tolist()
    opens = opens[keep_stocks].loc[prices.index]
    highs = highs[keep_stocks].loc[prices.index]
    lows = lows[keep_stocks].loc[prices.index]
    returns = compute_returns(prices)
    save_cache(prices, volumes, returns, opens, highs, lows)

    logger.info(f'Incremental update complete: {prices.shape[0]} days × '
                f'{prices.shape[1]} stocks')
    return {'close': prices, 'open': opens, 'high': highs,
            'low': lows, 'volume': volumes, 'return': returns}


# ═══════════════════════════════════════════════
# 市值数据加载
# ═══════════════════════════════════════════════

TOTAL_SHARES_CACHE = os.path.join(CACHE_DIR, 'total_shares.json')


def load_market_cap(prices, stocks=None):
    """加载每日市值数据

    market_cap = 总股本(固定值) × 每日收盘价

    Args:
        prices: (T × N) DataFrame, 收盘价
        stocks: list of str, 股票代码列表. 若为 None 则从 prices.columns 获取

    Returns:
        (T × N) DataFrame, 每日市值, 或 None (失败时)
    """
    if stocks is None:
        stocks = prices.columns.tolist()

    # 读取/下载总股本
    total_shares = {}
    if os.path.exists(TOTAL_SHARES_CACHE):
        try:
            import json
            with open(TOTAL_SHARES_CACHE) as f:
                total_shares = json.load(f)
            logger.info(f'Total shares cache loaded: {len(total_shares)} stocks')
        except Exception:
            pass

    needed = [s for s in stocks if s not in total_shares]
    if needed:
        import baostock as _bs
        import time
        _bs.login()
        logger.info(f'Downloading total shares for {len(needed)} stocks via Baostock ...')
        for i, sym in enumerate(needed):
            try:
                code = f"sh.{sym}" if sym.startswith(('6', '688')) else f"sz.{sym}"
                rs = _bs.query_profit_data(code=code, year=2025, quarter=4)
                while (rs.error_code == '0') and rs.next():
                    row = rs.get_row_data()
                    shares = float(row[9])  # index 9 = total_shares
                    if shares > 0:
                        total_shares[sym] = shares
                    break
            except Exception:
                pass
            if (i + 1) % 50 == 0:
                logger.info(f'  {i+1}/{len(needed)} shares loaded')
        _bs.logout()

        try:
            import json
            os.makedirs(os.path.dirname(TOTAL_SHARES_CACHE), exist_ok=True)
            with open(TOTAL_SHARES_CACHE, 'w') as f:
                json.dump(total_shares, f)
            logger.info(f'Total shares cached: {len(total_shares)} stocks')
        except Exception:
            pass

    # 构造市值矩阵
    valid_stocks = [s for s in stocks if s in total_shares and s in prices.columns]
    if not valid_stocks:
        logger.warning('No market cap data available')
        return None

    shares_series = pd.Series({s: total_shares[s] for s in valid_stocks})
    market_cap = prices[valid_stocks].mul(shares_series, axis=1)

    logger.info(f'Market cap: {market_cap.shape}')
    return market_cap
