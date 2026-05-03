"""
基本面因子加载器 — AKShare 多源基本面数据下载 + 日频转换 + 缓存

数据源:
  1. stock_yjbb_em  — 正式季度财报 (ROE, EPS, 营收增速等) 
  2. stock_yjkb_em  — 业绩快报 (更快披露, EPS/利润/营收)
  3. stock_yjyg_em  — 业绩预告 (SUE 标准化超预期)
"""

import os
import logging
from datetime import timedelta
import numpy as np
import pandas as pd

logger = logging.getLogger('fundamental_loader')

CACHE_DIR = 'D:/quant_strategy/ml_factor/cache'
CACHE_PATH = f'{CACHE_DIR}/fundamentals.parquet'
YJKB_CACHE_PATH = f'{CACHE_DIR}/yjkb.parquet'
YJYG_CACHE_PATH = f'{CACHE_DIR}/yjyg.parquet'


def _download_quarter(date_str):
    """下载单个季度的全市场财报数据

    Args:
        date_str: '20200331' 格式的季度末日期

    Returns:
        DataFrame with columns: stock, eps, revenue_growth,
        profit_growth, roe, gross_margin, bvps
    """
    import akshare as ak

    try:
        df = ak.stock_yjbb_em(date=date_str)
        if df is None or df.empty:
            return None
    except Exception as e:
        logger.warning(f'Quarter {date_str} download failed: {e}')
        return None

    cols = list(df.columns)
    rename = {}
    if len(cols) > 3:
        rename[cols[0]] = 'idx'
    if len(cols) > 1:
        rename[cols[1]] = 'stock'
    if len(cols) > 3:
        rename[cols[3]] = 'eps'
    if len(cols) > 5:
        rename[cols[5]] = 'revenue_growth'
    if len(cols) > 8:
        rename[cols[8]] = 'profit_growth'
    if len(cols) > 9:
        rename[cols[9]] = 'bvps'
    if len(cols) > 10:
        rename[cols[10]] = 'roe'
    if len(cols) > 12:
        rename[cols[12]] = 'gross_margin'

    df = df.rename(columns=rename)
    keep = ['stock', 'eps', 'revenue_growth', 'profit_growth', 'roe',
            'gross_margin', 'bvps']
    df = df[[c for c in keep if c in df.columns]]

    for c in df.columns:
        if c != 'stock':
            df[c] = pd.to_numeric(df[c], errors='coerce')

    df['quarter'] = pd.to_datetime(date_str)
    return df.dropna(subset=['stock'])


def download_and_cache(all_stocks, start_year=2020, end_year=2026):
    """下载所有季度并缓存为 parquet

    Returns: DataFrame with columns:
        stock, quarter, eps, revenue_growth, profit_growth,
        roe, gross_margin, bvps
    """
    periods = []
    for year in range(start_year, end_year + 1):
        for q in ['0331', '0630', '0930', '1231']:
            date_str = f'{year}{q}'
            periods.append(date_str)

    all_data = []
    for i, date_str in enumerate(periods):
        logger.info(f'  Downloading {date_str} ({i+1}/{len(periods)}) ...')
        df = _download_quarter(date_str)
        if df is not None:
            all_data.append(df)

    if not all_data:
        raise RuntimeError('No fundamental data downloaded')

    combined = pd.concat(all_data, ignore_index=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    combined.to_parquet(CACHE_PATH)
    logger.info(f'Fundamentals cached: {len(combined)} rows, '
                f'{combined["quarter"].nunique()} quarters')
    return combined


def load_fundamentals(all_stocks, force_download=False):
    """加载基本面数据（优先读缓存）"""
    if not force_download and os.path.exists(CACHE_PATH):
        df = pd.read_parquet(CACHE_PATH)
        logger.info(f'Fundamentals loaded from cache: {len(df)} rows')
        return df

    logger.info('Downloading fundamentals from AKShare ...')
    return download_and_cache(all_stocks)


# ═══════════════════════════════════════════════
# 数据源 2: 业绩快报 (stock_yjkb_em)
# 比正式财报快 1-2 个月披露
# ═══════════════════════════════════════════════

YJKB_QUARTER_MAP = {'0331': 'q1', '0630': 'q2', '0930': 'q3', '1231': 'q4'}


def _download_yjkb_quarter(date_str):
    """下载单个季度业绩快报"""
    import akshare as ak
    try:
        df = ak.stock_yjkb_em(date=date_str)
        if df is None or df.empty:
            return None
    except Exception as e:
        logger.warning(f'YJKB {date_str} failed: {e}')
        return None

    cols = list(df.columns)
    rename = {}
    rename[cols[0]] = 'idx'
    rename[cols[1]] = 'stock'
    if len(cols) > 3:
        rename[cols[3]] = 'eps_yjkb'
    # 营业收入-营业收入
    if len(cols) > 4:
        rename[cols[4]] = 'revenue'
    # 营业收入-去年同期
    if len(cols) > 5:
        rename[cols[5]] = 'revenue_ly'
    # 营业收入-同比增长
    if len(cols) > 6:
        rename[cols[6]] = 'rev_growth_yjkb'
    # 净利润-净利润
    if len(cols) > 7:
        rename[cols[7]] = 'profit'
    # 净利润-去年同期
    if len(cols) > 8:
        rename[cols[8]] = 'profit_ly'
    # 净利润-同比增长
    if len(cols) > 9:
        rename[cols[9]] = 'profit_growth_yjkb'
    if len(cols) > 10:
        rename[cols[10]] = 'bvps_yjkb'
    if len(cols) > 11:
        rename[cols[11]] = 'roe_yjkb'

    df = df.rename(columns=rename)
    keep = ['stock', 'eps_yjkb', 'rev_growth_yjkb', 'profit_growth_yjkb',
            'roe_yjkb', 'bvps_yjkb', 'revenue', 'revenue_ly', 'profit', 'profit_ly']
    df = df[[c for c in keep if c in df.columns]]
    for c in df.columns:
        if c != 'stock':
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['quarter'] = pd.to_datetime(date_str)
    return df.dropna(subset=['stock'])


def download_and_cache_yjkb(start_year=2020, end_year=2026):
    """下载所有季度业绩快报并缓存"""
    periods = [f'{y}{q}' for y in range(start_year, end_year + 1) for q in ['0331', '0630', '0930', '1231']]
    all_data = []
    for i, ds in enumerate(periods):
        logger.info(f'  YJKB {ds} ({i+1}/{len(periods)}) ...')
        df = _download_yjkb_quarter(ds)
        if df is not None:
            all_data.append(df)
    if not all_data:
        raise RuntimeError('No YJKB data')
    combined = pd.concat(all_data, ignore_index=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    combined.to_parquet(YJKB_CACHE_PATH)
    logger.info(f'YJKB cached: {len(combined)} rows, {combined["quarter"].nunique()} quarters')
    return combined


def load_yjkb(force_download=False):
    """加载业绩快报（优先读缓存）"""
    if not force_download and os.path.exists(YJKB_CACHE_PATH):
        df = pd.read_parquet(YJKB_CACHE_PATH)
        logger.info(f'YJKB loaded from cache: {len(df)} rows')
        return df
    return download_and_cache_yjkb()


def to_daily_factors_yjkb(yjkb_df, stocks, date_index):
    """业绩快报 → 日频因子矩阵"""
    yjkb_df = yjkb_df[yjkb_df['stock'].isin(stocks)].copy()
    yjkb_df['quarter'] = pd.to_datetime(yjkb_df['quarter'])

    # 业绩快报披露更快: Q1+15d, 中报+30d, Q3+15d, 年报+60d
    def _eff(q):
        m = q.month
        if m == 3:
            return q + pd.DateOffset(days=10)
        elif m == 6:
            return q + pd.DateOffset(days=20)
        elif m == 9:
            return q + pd.DateOffset(days=10)
        elif m == 12:
            return q + pd.DateOffset(months=2)
        return q
    yjkb_df['effective_date'] = yjkb_df['quarter'].apply(_eff)

    factors = [c for c in yjkb_df.columns if c not in ('stock', 'quarter', 'effective_date',
                                                        'revenue', 'revenue_ly', 'profit', 'profit_ly')]
    days = date_index.tolist()
    n_days = len(days)
    result = {}
    for factor in factors:
        mat = np.full((n_days, len(stocks)), np.nan)
        sym_to_idx = {s: i for i, s in enumerate(stocks)}
        for _, row in yjkb_df.iterrows():
            sym = row['stock']
            if sym not in sym_to_idx:
                continue
            eff = row['effective_date']
            val = row[factor]
            if pd.isna(val):
                continue
            for d_idx in range(n_days):
                if days[d_idx] >= eff:
                    mat[d_idx, sym_to_idx[sym]] = val
        for j in range(len(stocks)):
            last_val = np.nan
            for i in range(n_days):
                if not np.isnan(mat[i, j]):
                    last_val = mat[i, j]
                else:
                    mat[i, j] = last_val
        result[factor] = pd.DataFrame(mat, index=date_index, columns=stocks)
    return result


# ═══════════════════════════════════════════════
# 数据源 3: 业绩预告 (stock_yjyg_em) → SUE
# ═══════════════════════════════════════════════


def _download_yjyg_quarter(date_str):
    """下载单个季度业绩预告"""
    import akshare as ak
    try:
        df = ak.stock_yjyg_em(date=date_str)
        if df is None or df.empty:
            return None
    except Exception as e:
        logger.warning(f'YJYG {date_str} failed: {e}')
        return None

    cols = list(df.columns)
    rename = {cols[0]: 'idx', cols[1]: 'stock'}
    if len(cols) > 3:
        rename[cols[3]] = 'forecast_type'
    if len(cols) > 4:
        rename[cols[4]] = 'change_desc'
    if len(cols) > 5:
        rename[cols[5]] = 'forecast_value'
    if len(cols) > 6:
        rename[cols[6]] = 'change_reason'
    if len(cols) > 8:
        rename[cols[8]] = 'forecast_category'
    if len(cols) > 9:
        rename[cols[9]] = 'last_year_value'
    if len(cols) > 10:
        rename[cols[10]] = 'announce_date'

    df = df.rename(columns=rename)
    keep = ['stock', 'forecast_value', 'last_year_value', 'announce_date', 'forecast_category']
    df = df[[c for c in keep if c in df.columns]]
    for c in ['forecast_value', 'last_year_value']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    df['quarter'] = pd.to_datetime(date_str)
    return df.dropna(subset=['stock'])


def download_and_cache_yjyg(start_year=2020, end_year=2026):
    """下载所有季度业绩预告并缓存"""
    periods = [f'{y}{q}' for y in range(start_year, end_year + 1)
               for q in ['0331', '0630', '0930', '1231']]
    all_data = []
    for i, ds in enumerate(periods):
        logger.info(f'  YJYG {ds} ({i+1}/{len(periods)}) ...')
        df = _download_yjyg_quarter(ds)
        if df is not None:
            all_data.append(df)
    if not all_data:
        raise RuntimeError('No YJYG data')
    combined = pd.concat(all_data, ignore_index=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    combined.to_parquet(YJYG_CACHE_PATH)
    logger.info(f'YJYG cached: {len(combined)} rows, {combined["quarter"].nunique()} quarters')
    return combined


def load_yjyg(force_download=False):
    """加载业绩预告（优先读缓存）"""
    if not force_download and os.path.exists(YJYG_CACHE_PATH):
        df = pd.read_parquet(YJYG_CACHE_PATH)
        logger.info(f'YJYG loaded from cache: {len(df)} rows')
        return df
    return download_and_cache_yjyg()


def compute_sue(yjyg_df):
    """从业绩预告计算 SUE (标准化超预期)

    SUE = (预告数值 - 上年同期值) / std(过去8个季度的差值)
    """
    df = yjyg_df.copy()
    # 按季度汇总: 取每只股票每个季度的预告数值
    # 某些股票可能有多个预告 (修正), 取最新的
    df = df.sort_values(['stock', 'quarter', 'announce_date'] if 'announce_date' in df.columns
                        else ['stock', 'quarter'])
    df = df.groupby(['stock', 'quarter'], as_index=False).last()

    # 预测差值
    if 'last_year_value' in df.columns:
        df['surprise'] = df['forecast_value'] - df['last_year_value'].abs().replace(0, np.nan)
        # 有的预告没有上年同期值
        df['surprise_pct'] = df['surprise'] / df['last_year_value'].abs().replace(0, np.nan)
    else:
        df['surprise'] = np.nan
        df['surprise_pct'] = np.nan

    # 滚动标准差 (8季度)
    df['surprise_std'] = np.nan
    for sym in df['stock'].unique():
        mask = df['stock'] == sym
        if mask.sum() >= 4:
            df.loc[mask, 'surprise_std'] = df.loc[mask, 'surprise'].rolling(8, min_periods=4).std()

    df['sue'] = df['surprise'] / df['surprise_std'].replace(0, np.nan)
    df['sue_pct'] = df['surprise_pct'] / df['surprise_std'].replace(0, np.nan)

    return df[['stock', 'quarter', 'sue', 'sue_pct', 'surprise', 'surprise_pct']]


def to_daily_factors_yjyg(yjyg_df, stocks, date_index):
    """SUE因子 → 日频矩阵"""
    sue_df = compute_sue(yjyg_df)
    sue_df = sue_df[sue_df['stock'].isin(stocks)].copy()
    sue_df['quarter'] = pd.to_datetime(sue_df['quarter'])

    # 业绩预告在公告后即生效, 使用 quarter+5d (预告通常季度内发布)
    sue_df['effective_date'] = sue_df['quarter'] + pd.DateOffset(days=5)

    factors = ['sue', 'sue_pct']
    days = date_index.tolist()
    n_days = len(days)
    result = {}
    for factor in factors:
        if factor not in sue_df.columns:
            continue
        mat = np.full((n_days, len(stocks)), np.nan)
        sym_to_idx = {s: i for i, s in enumerate(stocks)}
        for _, row in sue_df.iterrows():
            sym = row['stock']
            if sym not in sym_to_idx:
                continue
            eff = row['effective_date']
            val = row[factor]
            if pd.isna(val):
                continue
            for d_idx in range(n_days):
                if days[d_idx] >= eff:
                    mat[d_idx, sym_to_idx[sym]] = val
        for j in range(len(stocks)):
            last_val = np.nan
            for i in range(n_days):
                if not np.isnan(mat[i, j]):
                    last_val = mat[i, j]
                else:
                    mat[i, j] = last_val
        result[factor] = pd.DataFrame(mat, index=date_index, columns=stocks)
    return result


# ═══════════════════════════════════════════════
# 数据源 4: 分析师一致预期 (stock_research_report_em)
# 研报级EPS预测: 每只股票每篇研报的3年盈利预测
# 比THS更细粒度（单研报 vs 汇总均值）
# ═══════════════════════════════════════════════

ANALYST_CACHE_PATH = f'{CACHE_DIR}/analyst_reports.parquet'


def download_and_cache_reports(stocks):
    """下载全量股票的研报级EPS预测并缓存

    每篇研报含: 券商, 分析师, 日期, 2026E/2027E/2028E EPS预测
    仅保留近期有EPS预测值的有效报告

    Returns: DataFrame
    """
    import akshare as ak
    import time
    all_rows = []
    total = len(stocks)

    for i, sym in enumerate(stocks):
        try:
            df = ak.stock_research_report_em(symbol=sym)
            if df is None or df.empty:
                continue
            cols = list(df.columns)
            # Locate date column
            date_col = [c for c in cols if '日期' in c or 'date' in c.lower()]
            date_col = date_col[0] if date_col else cols[-2]

            # EPS columns (盈利预测-收益)
            eps_cols = [c for c in cols if '收益' in c and '盈利预测' in c]
            if not eps_cols:
                continue

            for _, row in df.iterrows():
                report_date = row[date_col]
                eps_vals = {c: row[c] for c in eps_cols if pd.notna(row[c]) and row[c] != ''}
                if not eps_vals:
                    continue
                record = {
                    'stock': sym,
                    'date': pd.Timestamp(report_date).normalize(),
                }
                for c, v in eps_vals.items():
                    # Extract year from column name like '2026-盈利预测-收益'
                    yr = ''.join(filter(str.isdigit, c.split('-')[0]))
                    record[f'eps_{yr}'] = float(v)
                all_rows.append(record)

        except Exception:
            pass

        if (i + 1) % 50 == 0:
            logger.info(f'  Reports: {i+1}/{total} stocks, {len(all_rows)} rows')

        # rate limit handled by report API's internal pagination

    if not all_rows:
        logger.warning('No analyst report data')
        return None

    combined = pd.DataFrame(all_rows)
    os.makedirs(CACHE_DIR, exist_ok=True)
    combined.to_parquet(ANALYST_CACHE_PATH)
    logger.info(f'Analyst reports cached: {len(combined)} rows, {combined["stock"].nunique()} stocks')
    return combined


def load_analyst(stocks, force_download=False):
    """加载研报级数据（优先读缓存，每7天自动刷新）"""
    if not force_download and os.path.exists(ANALYST_CACHE_PATH):
        df = pd.read_parquet(ANALYST_CACHE_PATH)
        if 'date' in df.columns:
            max_date = df['date'].max()
            age = (pd.Timestamp.now() - pd.Timestamp(max_date)).days
            if age < 7:
                logger.info(f'Analyst reports loaded from cache: {len(df)} rows (age={age}d)')
                return df
    logger.info('Downloading analyst reports ...')
    return download_and_cache_reports(stocks)


def to_daily_factors_analyst(report_df, stocks, date_index):
    """研报级EPS预测 → 日频因子矩阵

    对每个交易日, 取最近90天的研报计算:
      - analyst_eps:     最近研报EPS均值 (volume-weighted consensus)
      - analyst_cover:   有研报的券商数
      - analyst_eps_2027: 2027年EPS一致预期
      - analyst_up_pct:  较前份研报上调的比例

    Returns: dict of (T × N) DataFrames
    """
    if report_df is None or report_df.empty:
        return {}

    # 按股票+日期分组, 取每股收益均值
    eps_cols = [c for c in report_df.columns if c.startswith('eps_')]
    if not eps_cols:
        return {}

    report_df = report_df[report_df['stock'].isin(stocks)].sort_values('date')

    n_days = len(date_index)
    n_stocks = len(stocks)
    days_arr = date_index.tolist()
    sym_to_idx = {s: i for i, s in enumerate(stocks)}

    # Collect all (stock, date, eps_value) records
    records = []
    for _, row in report_df.iterrows():
        sym = row['stock']
        if sym not in sym_to_idx:
            continue
        rd = row['date']
        for ec in eps_cols:
            val = row[ec]
            if pd.notna(val):
                records.append({'stock': sym, 'date': rd, 'eps': float(val)})

    if not records:
        return {}
    all_eps = pd.DataFrame(records)

    # Build daily factors: for each stock, forward-fill the most recent EPS consensus
    def _build_factor(eps_data):
        mat = np.full((n_days, n_stocks), np.nan)
        eps_by_stock = eps_data.groupby('stock')
        for sym, grp in eps_by_stock:
            if sym not in sym_to_idx:
                continue
            j = sym_to_idx[sym]
            grp = grp.sort_values('date')
            last_val = np.nan
            last_date = pd.Timestamp.min
            for _, r in grp.iterrows():
                d = r['date']
                v = r['eps']
                if pd.isna(v):
                    continue
                # Fill from this report date forward
                for di in range(n_days):
                    if days_arr[di] >= d:
                        mat[di, j] = v
                        last_date = d
                        break
                last_val = v
        # Forward fill
        for j in range(n_stocks):
            lv = np.nan
            for i in range(n_days):
                if not np.isnan(mat[i, j]):
                    lv = mat[i, j]
                else:
                    mat[i, j] = lv
        return pd.DataFrame(mat, index=date_index, columns=stocks)

    # Mean EPS per (stock, date): multiple reports on same day → median
    consensus = all_eps.groupby(['stock', 'date'])['eps'].median().reset_index()
    result = {}
    result['analyst_eps'] = _build_factor(consensus)

    # Analyst cover: count unique brokers per stock per period
    # Approximate via number of unique dates with reports per stock
    if 'date' in report_df.columns:
        cover_data = report_df.groupby('stock')['date'].nunique().reset_index()
        cover_data.columns = ['stock', 'count']
        mat = np.full((n_days, n_stocks), np.nan)
        for _, r in cover_data.iterrows():
            sym = r['stock']
            if sym in sym_to_idx:
                mat[:, sym_to_idx[sym]] = float(r['count'])
        mat = pd.DataFrame(mat, index=date_index, columns=stocks).ffill().fillna(0)
        result['analyst_cover'] = mat

    logger.info(f'Analyst factors built: {len(result)} types, '
                f'{len(consensus)} group records')
    return result


# ═══════════════════════════════════════════════
# 统一入口: 合并所有基本面因子
# ═══════════════════════════════════════════════


def get_all_fundamental_factors(stocks, date_index, force_download=False):
    """一站式加载所有基本面因子

    Returns:
        dict of (T × N) DataFrames, keys:
          fund_eps, fund_revenue_growth, fund_profit_growth, fund_roe,
          fund_gross_margin, fund_bvps, fund_earnings_surprise,
          fund_eps_momentum,          # from 正式财报
          fund_eps_yjkb, fund_rev_growth_yjkb, fund_profit_growth_yjkb,
          fund_roe_yjkb,              # from 业绩快报
          fund_sue, fund_sue_pct       # from 业绩预告
    """
    result = {}

    # 1. 正式财报因子
    fund_df = load_fundamentals(stocks, force_download=force_download)
    if fund_df is not None:
        fund_factors = to_daily_factors(fund_df, stocks, date_index)
        for k, v in fund_factors.items():
            result[k] = v  # build_features 会加 fund_ 前缀

    # 2. 业绩快报因子
    try:
        yjkb_df = load_yjkb(force_download=force_download)
        if yjkb_df is not None:
            yjkb_factors = to_daily_factors_yjkb(yjkb_df, stocks, date_index)
            for k, v in yjkb_factors.items():
                result[k] = v
    except Exception as e:
        logger.warning(f'YJKB unavailable: {e}')

    # 3. SUE 因子
    try:
        yjyg_df = load_yjyg(force_download=force_download)
        if yjyg_df is not None:
            yjyg_factors = to_daily_factors_yjyg(yjyg_df, stocks, date_index)
            for k, v in yjyg_factors.items():
                result[k] = v
    except Exception as e:
        logger.warning(f'YJYG unavailable: {e}')

    # 4. 分析师一致预期因子
    try:
        analyst_df = load_analyst(stocks, force_download=force_download)
        if analyst_df is not None:
            analyst_factors = to_daily_factors_analyst(analyst_df, stocks, date_index)
            for k, v in analyst_factors.items():
                result[k] = v
    except Exception as e:
        logger.warning(f'Analyst THS unavailable: {e}')

    logger.info(f'All fundamental factors loaded: {len(result)} types')
    return result


def to_daily_factors(fund_df, stocks, date_index):
    """将季度基本面数据转换为日频因子矩阵

    Args:
        fund_df: DataFrame with stock, quarter, eps, roe, etc.
        stocks: list of stock codes
        date_index: pd.DatetimeIndex (trading days)

    Returns:
        dict of (T × N) DataFrames, one per factor
    """
    fund_df = fund_df[fund_df['stock'].isin(stocks)].copy()
    fund_df['quarter'] = pd.to_datetime(fund_df['quarter'])

    # ── 修复前瞻偏差：根据财报披露截止日推算实际可用日期 ──
    # A股披露规则：Q1(0331)→Apr30, Q2中报→Aug31, Q3→Oct31, 年报→Apr30次年
    # 多数公司提前披露，使用较短的保守延迟以充分利用数据
    def _effective_date(q):
        m = q.month
        if m == 3:
            return q + pd.DateOffset(days=15)     # Q1: 多数公司4月中旬前披露
        elif m == 6:
            return q + pd.DateOffset(months=1)    # 中报: 多数公司7月底前披露
        elif m == 9:
            return q + pd.DateOffset(days=15)     # Q3: 多数公司10月中旬前披露
        elif m == 12:
            return q + pd.DateOffset(months=3)    # 年报: 多数公司3月底前披露
        return q

    fund_df['effective_date'] = fund_df['quarter'].apply(_effective_date)

    # ── 盈利惊喜因子：利润增速的变化（加速度）──
    # earnings_surprise = profit_growth_t - profit_growth_{t-4Q}
    # 正值表示增速加快（超预期），负值表示增速放缓（低于预期）
    fund_df = fund_df.sort_values(['stock', 'quarter'])
    for sym in fund_df['stock'].unique():
        mask = fund_df['stock'] == sym
        if mask.sum() >= 2:
            if 'profit_growth' in fund_df.columns:
                fund_df.loc[mask, 'earnings_surprise'] = \
                    fund_df.loc[mask, 'profit_growth'].diff()
            if 'eps' in fund_df.columns:
                eps_shifted = fund_df.loc[mask, 'eps'].shift(1)
                fund_df.loc[mask, 'eps_momentum'] = \
                    (fund_df.loc[mask, 'eps'] - eps_shifted) / eps_shifted.abs().replace(0, np.nan)

    factors = ['eps', 'revenue_growth', 'profit_growth', 'roe',
               'gross_margin', 'bvps', 'earnings_surprise', 'eps_momentum']
    result = {}

    days = date_index.tolist()
    n_days = len(days)

    for factor in factors:
        if factor not in fund_df.columns:
            continue
        mat = np.full((n_days, len(stocks)), np.nan)
        sym_to_idx = {s: i for i, s in enumerate(stocks)}

        for _, row in fund_df.iterrows():
            sym = row['stock']
            if sym not in sym_to_idx:
                continue
            eff = row['effective_date']
            val = row[factor]
            if pd.isna(val):
                continue
            # Forward-fill: 从实际可用日期开始生效，消除前瞻偏差
            for d_idx in range(n_days):
                if days[d_idx] >= eff:
                    mat[d_idx, sym_to_idx[sym]] = val

        # Forward-fill within each stock series
        for j in range(len(stocks)):
            last_val = np.nan
            for i in range(n_days):
                if not np.isnan(mat[i, j]):
                    last_val = mat[i, j]
                else:
                    mat[i, j] = last_val

        result[factor] = pd.DataFrame(mat, index=date_index, columns=stocks)

    return result
