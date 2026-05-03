"""实盘过滤器 — ST/涨跌停排除 + 行业集中度限制

确保 paper_trading 输出的 Top-K 是可交易的股票，
避免买到一字板、ST、或同行业过度集中。
"""

import logging

logger = logging.getLogger('filters')


def is_st(symbol):
    """判断是否为 ST/*ST 股票（通过股票名称）"""
    from utils.name_mapper import get_stock_name
    name = get_stock_name(symbol)
    return 'ST' in name or name == symbol  # 名称含 ST 或查询失败


def is_limit_up(high, low, close, prev_close, symbol,
                volume=None, avg_volume=None):
    """判断是否涨停（买不进去）

    涨停判定条件:
    1. 涨幅达到涨跌停板的 95% 以上
    2. 最高价约等于收盘价（封在板上）
    3. (可选) 成交量远低于近期均值（封板无人卖）
    """
    if prev_close <= 0 or close <= 0:
        return False

    ret = (close - prev_close) / prev_close

    # Kechuang / ChiNext: 20%, else 10%
    lim = 0.20 if str(symbol).startswith(('688', '300', '301')) else 0.10

    if not (ret >= lim * 0.95 and high <= close * 1.001):
        return False

    # 若有成交量数据，追加验证：涨停时成交量应极低
    if volume is not None and avg_volume is not None and avg_volume > 0:
        if volume > avg_volume * 0.3:  # 放量则不是一字板
            return False

    return True


def is_limit_down(high, low, close, prev_close, symbol,
                  volume=None, avg_volume=None):
    """判断是否跌停（卖不出去）

    跌停判定条件:
    1. 跌幅达到涨跌停板的 95% 以上
    2. 最低价约等于收盘价（封在板上）
    3. (可选) 成交量远低于近期均值（封板无人买）
    """
    if prev_close <= 0 or close <= 0:
        return False

    ret = (close - prev_close) / prev_close
    lim = 0.20 if str(symbol).startswith(('688', '300', '301')) else 0.10

    if not (ret <= -lim * 0.95 and low >= close * 0.999):
        return False

    if volume is not None and avg_volume is not None and avg_volume > 0:
        if volume > avg_volume * 0.3:
            return False

    return True


def is_tradable(symbol, prices_today, prev_prices):
    """综合判断某只股票当日是否可交易（非 ST + 非涨跌停）

    Args:
        symbol: 股票代码
        prices_today: (N,) Series, 今日 OHLC 数据 (index: open,high,low,close)
        prev_prices: (N,) Series, 昨日数据

    Returns:
        bool
    """
    if is_st(symbol):
        return False

    close = prices_today.get('close', 0)
    high = prices_today.get('high', close)
    low = prices_today.get('low', close)
    prev_close = prev_prices.get(symbol, close) if hasattr(prev_prices, 'get') else close

    # 允许获取 prev_close from a Series
    try:
        prev_close = prev_prices[symbol]
    except (TypeError, KeyError):
        prev_close = close

    if is_limit_up(high, low, close, prev_close, symbol):
        return False
    if is_limit_down(high, low, close, prev_close, symbol):
        return False

    return True


def filter_topk(pred_df, industry_map, top_k=5, max_per_industry=2):
    """按预测收益率排序，挑 Top-K，保证同行业不超过 max_per_industry

    Args:
        pred_df: DataFrame with columns 'stock', 'predict_return', 'last_close'
        industry_map: dict {code: industry_name}
        top_k: 最终选出多少只
        max_per_industry: 每个行业最多选几只

    Returns:
        list of str: 筛选后的股票代码
    """
    groups = industry_map.get('groups', {})
    code_to_ind = industry_map.get('map', {})

    # 按预测收益率降序
    ranked = pred_df.sort_values('predict_return', ascending=False)

    selected = []
    industry_count = {}  # {industry: count}

    for _, row in ranked.iterrows():
        sym = row['stock']
        if len(selected) >= top_k:
            break

        ind = code_to_ind.get(sym, '其他')
        count = industry_count.get(ind, 0)

        if count >= max_per_industry:
            continue  # 该行业已满

        selected.append(sym)
        industry_count[ind] = count + 1

    return selected


def get_topk_safe(pred_df, prices_today, prev_close, industry_map,
                  top_k=5, max_per_industry=2):
    """完整的选股流程：过滤不可交易标的 + 行业分散 + 取 Top-K

    Returns:
        list of str
    """
    # Step 1: 过滤 non-tradable
    valid_stocks = []
    for _, row in pred_df.iterrows():
        sym = row['stock']
        try:
            close = row['last_close']
            prev = prev_close.get(sym, close)
            if not is_st(sym) and not is_limit_up(close, close, close, prev, sym) \
               and not is_limit_down(close, close, close, prev, sym):
                valid_stocks.append(sym)
        except Exception:
            valid_stocks.append(sym)  # 数据缺失时保留

    if not valid_stocks:
        logger.warning('All stocks filtered out, falling back to raw prediction')
        valid_stocks = pred_df['stock'].tolist()

    filtered_df = pred_df[pred_df['stock'].isin(valid_stocks)]

    # Step 2: Industry diversification
    return filter_topk(filtered_df, industry_map, top_k, max_per_industry)
