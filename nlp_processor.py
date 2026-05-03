"""
NLP 情感因子生成器 v2.0

双模式架构:
  - Live 模式:  AKShare 拉真新闻 → LLM API 打分 → CSV 增量缓存
  - Backtest 模式:  Mock 随机游走（适用历史期无新闻数据）

补丁清单:
  #1  LLM JSON 鲁棒解析（正则提取 markdown 代码块 + 裸 JSON）
  #2  交易日历对齐（14:45 截断 + 周末/节假日归入下个交易日）
  #3  Token 成本控制（每只股票每天最多 10 条新闻，挑标题最长的）
  #4  增量写入缓存（mode='a'，先查后写，避免重复调用 API）
"""

import os
import re
import csv
import json
import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# AKShare compatibility on Python 3.13+
pd.options.future.infer_string = False

logger = logging.getLogger('nlp_processor')

# ============================================================
# 缓存机制 (补丁 #4)
# ============================================================


def _load_nlp_cache(cache_path):
    """读取已有 NLP 缓存 → dict {(date_str, stock): (score, reason)}

    自动过滤异常缓存（api_error / parse_error / Authentication Fails 等），
    这些条目会被忽略，强制重新调用 LLM。
    """
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                reason = row.get('reason', '')
                # 跳过污染记录
                if any(kw in reason.lower() for kw in (
                        'api_error', 'authentication fails', 'openai_not_installed',
                        'parse_error', 'empty_response', 'governor')):
                    continue
                key = (row['date'], row['stock'])
                cache[key] = (float(row['score']), reason)
    return cache


def _append_nlp_cache(cache_path, date_str, stock, score, reason):
    """增量追加一行到 CSV 缓存（补丁 #4: mode='a'）"""
    file_exists = os.path.exists(cache_path)
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['date', 'stock', 'score', 'reason'])
        writer.writerow([date_str, stock, f'{score:.6f}', reason])


# ============================================================
# 新闻拉取 (AKShare)
# ============================================================


def fetch_daily_news(symbol):
    """从东方财富拉取个股最新新闻（最多 100 条）

    Parameters
    ----------
    symbol : str, e.g. '600519'

    Returns
    -------
    DataFrame with columns: title, content, pub_time (datetime), source
    失败时返回空 DataFrame
    """
    try:
        import akshare as ak
        df = ak.stock_news_em(symbol=symbol)
    except Exception as e:
        logger.warning(f'fetch_daily_news({symbol}): AKShare error: {e}')
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    # 重命名列（遮住编码问题的中文列名，按位置取）
    cols = list(df.columns)
    rename = {}
    if len(cols) >= 4:
        rename[cols[1]] = 'title'
        rename[cols[2]] = 'content'
        rename[cols[3]] = 'pub_time'
    if len(cols) >= 5:
        rename[cols[4]] = 'source'
    df = df.rename(columns=rename)

    # 保留有效列
    keep = ['title', 'content', 'pub_time']
    if 'source' in df.columns:
        keep.append('source')
    df = df[[c for c in keep if c in df.columns]]

    # 解析发布时间
    df['pub_time'] = pd.to_datetime(df['pub_time'], errors='coerce')
    df = df.dropna(subset=['pub_time', 'title'])

    # 清洗标题
    df['title'] = df['title'].astype(str).str.strip()
    df['content'] = df['content'].astype(str).str.strip()

    return df


# ============================================================
# 新闻截断 (补丁 #3): 每天每只股票最多 10 条，挑标题最长的
# ============================================================


def _select_top_news(news_df, max_count=10):
    """挑选最有信息量的新闻（标题越长通常信息越足）"""
    if len(news_df) <= max_count:
        return news_df
    lens = news_df['title'].str.len()
    top_idx = lens.nlargest(max_count).index
    return news_df.loc[top_idx]


# ============================================================
# LLM JSON 鲁棒解析 (补丁 #1)
# ============================================================


def _parse_llm_json(raw_text):
    """从 LLM 回复中精准提取 JSON，兼容 markdown 代码块、截断 JSON 等

    策略:
      1. 正则匹配 ```json ... ``` or ``` ... ```
      2. 正则匹配裸 { ... } 结构（含 score 字段）
      3. json.loads + 字段校验 + clip score 到 [-1, 1]
      4. 截断 JSON 修复: 尝试补分号、闭括号
    """
    if not raw_text or not raw_text.strip():
        return {'score': 0.0, 'reason': 'empty_response'}

    text = raw_text.strip()

    # Step 1: 提取 markdown 代码块
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if m:
        text = m.group(1).strip()

    # Step 2: 提取裸 JSON 对象（包含 score 字段）
    m = re.search(r'\{[^{}]*"score"[^{}]*\}', text, re.DOTALL)
    if m:
        text = m.group(0).strip()

    # Step 3: 尝试直接解析
    try:
        obj = json.loads(text)
        score = float(obj.get('score', 0.0))
        score = max(-1.0, min(1.0, score))
        reason = str(obj.get('reason', ''))[:200]
        return {'score': score, 'reason': reason}
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Step 4: 截断修复 — 尝试补全未闭合的字符串和括号
    for patched in [
        text + '"}',                           # 漏了闭引号 + 闭括号
        text + '\"}',                          # 漏了闭引号 + 闭括号 (带转义)
        text.rstrip('"') + '"}',               # 截断在引号后
        text.rstrip(',') + '}',                # 截断在逗号后
        re.sub(r'("reason"\s*:\s*")(.*)', r'\1\2"}', text),
        # 如果连 score 都没闭合:
        '{"score": 0.0, "reason": "parse_failed"}',
    ]:
        try:
            if isinstance(patched, str):
                obj = json.loads(patched)
                score = float(obj.get('score', 0.0))
                score = max(-1.0, min(1.0, score))
                reason = str(obj.get('reason', ''))[:200]
                return {'score': score, 'reason': reason}
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    logger.warning(f'JSON parse failed: {raw_text[:120]}')
    return {'score': 0.0, 'reason': 'parse_error'}


# ============================================================
# 指数退避重试机制 (限流安全网)
# ============================================================


def _retry_with_backoff(func, max_retries=3, base_delay=1.5):
    """指数退避重试: 遇到 429/502/超时 自动等待后重试

    Parameters
    ----------
    func : callable, 无参数函数，返回 LLM 响应
    max_retries : int, 最多重试次数（总计 1 + max_retries 次尝试）
    base_delay : float, 首次重试等待秒数，之后每次翻倍

    Returns
    -------
    func 的返回值

    Raises
    ------
    重试耗尽后抛出最后一次异常
    """
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as e:
            last_error = e
            msg = str(e).lower()
            is_retryable = any(kw in msg for kw in (
                '429', 'rate limit', 'rate exceeded',
                '502', '503', 'bad gateway', 'service unavailable',
                'timeout', 'timed out', 'connection',
                'overloaded', 'try again',
            ))
            if not is_retryable or attempt >= max_retries:
                break
            delay = base_delay * (2 ** attempt)
            logger.warning(
                f'Rate-limited/HTP error (attempt {attempt+1}/{max_retries}). '
                f'Waiting {delay:.1f}s ...  ({str(e)[:80]})')
            time.sleep(delay)

    raise last_error


# ============================================================
# LLM API 调用 (OpenAI 兼容接口)
# ============================================================


_LLM_PROMPT = """你是一位专业的A股量化分析师。请根据以下关于股票 {symbol} 的近期新闻，
评估这些信息对未来5个交易日股价走势的潜在影响。

输出严格的JSON格式，不要包含任何markdown代码块标记或额外解释:
{{"score": <float>, "reason": "<一句话简述判断依据>"}}

score取值必须在[-1.0, 1.0]之间:
  -1.0 ~ -0.3: 显著利空 (重大负面消息)
  -0.3 ~ +0.3: 中性/影响有限
  +0.3 ~ +1.0: 显著利好 (重大正面消息)

新闻内容:
{news_text}"""


def analyze_sentiment_with_llm(news_text, api_key, model='gpt-4o-mini',
                               base_url=None):
    """调用大模型 API 对新闻进行情感打分

    Parameters
    ----------
    news_text : str
        拼接好的新闻文本
    api_key : str
    model : str
        LLM 模型名，默认 gpt-4o-mini (成本最低)
    base_url : str or None
        API 端点。None 时从环境变量 OPENAI_BASE_URL 读，
        否则默认 OpenAI 官方。设置此参数可对接 DeepSeek / 通义千问。

    Returns
    -------
    dict: {'score': float, 'reason': str}
    """
    if not news_text or not news_text.strip():
        return {'score': 0.0, 'reason': 'no_news'}

    if base_url is None:
        base_url = os.environ.get('OPENAI_BASE_URL',
                                  'https://api.openai.com/v1')

    prompt = _LLM_PROMPT.format(symbol='this stock', news_text=news_text[:3000])

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=30)

        def _call_api():
            return client.chat.completions.create(
                model=model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=0.1,
                max_tokens=800,
            )

        response = _retry_with_backoff(_call_api, max_retries=3, base_delay=1.5)

        raw = response.choices[0].message.content or ''

        # DeepSeek models may only output reasoning_content when prompt is long.
        # Fall back to reasoning_content if main content is empty.
        if not raw or not raw.strip():
            msg = response.choices[0].message
            raw = getattr(msg, 'reasoning_content', '') or ''
            if not raw or not raw.strip():
                # Also check model_extra dict for hidden content
                extra = getattr(msg, 'model_extra', {}) or {}
                raw = extra.get('content', '') or raw

        return _parse_llm_json(raw)

    except ImportError:
        logger.error('openai library not installed. Run: pip install openai')
        return {'score': 0.0, 'reason': 'openai_not_installed'}
    except Exception as e:
        logger.warning(f'LLM API error (exhausted retries): {e}')
        return {'score': 0.0, 'reason': f'api_error: {str(e)[:80]}'}


# ============================================================
# 主调函数: 逐日拉新闻 + LLM 打分 + 交易日历对齐 (补丁 #2)
# ============================================================


def get_nlp_factor_series(symbol, dates, api_key=None, model=None,
                          base_url=None, cache_path=None):
    """为某只股票的时间序列逐日生成 NLP 情感得分

    Parameters
    ----------
    symbol : str
        股票代码，如 '600519'
    dates : pd.DatetimeIndex
    api_key, model, base_url : 默认从 config.py 读取
    cache_path : str or None
    """
    from config import LLM_MODEL, LLM_BASE_URL, LLM_API_KEY

    if api_key is None:
        api_key = LLM_API_KEY or os.environ.get('OPENAI_API_KEY', '')
    if model is None:
        model = LLM_MODEL
    if base_url is None:
        base_url = LLM_BASE_URL

    if cache_path is None:
        cache_path = os.path.join(Path(__file__).resolve().parent,
                                   'cache', 'nlp_cache.csv')

    # 构建交易日快速查找（O(1) 判断某日是否为交易日）
    trading_days_set = set(pd.to_datetime(d).date() for d in dates)
    trading_days_list = sorted(trading_days_set)

    # 辅助: 找到 ≥ 给定日期的第一个交易日
    def next_trading_day(d):
        for td in trading_days_list:
            if td >= d:
                return td
        return trading_days_list[-1]

    def find_prev_trading_day(d):
        for td in reversed(trading_days_list):
            if td < d:
                return td
        return trading_days_list[0]

    # 加载已有缓存 (补丁 #4)
    cache = _load_nlp_cache(cache_path)
    cache_hits = 0

    # 拉取全部可用新闻（最新 100 条）
    news_df = fetch_daily_news(symbol)
    if news_df.empty:
        logger.info(f'{symbol}: no news from AKShare, filling 0.0')
        return pd.Series(0.0, index=dates, name=symbol)

    # 按发布时间分区: 属于哪个交易日
    news_df['trade_date'] = None
    for idx in news_df.index:
        pub = news_df.loc[idx, 'pub_time']
        pub_d = pub.date()
        pub_h = pub.hour
        pub_m = pub.minute

        # 14:45 截断: 之后发布的新闻, 按 14:45 前处理算当天, 否则算次日
        if pub_h > 14 or (pub_h == 14 and pub_m >= 45):
            # 归入下一个交易日
            candidate = next_trading_day(pub_d + pd.Timedelta(days=1))
        else:
            candidate = pub_d

        # 如果 candidate 不是交易日 (不可达边界), 找下一个交易日
        if candidate not in trading_days_set:
            candidate = next_trading_day(candidate)

        news_df.loc[idx, 'trade_date'] = candidate

    news_df = news_df.dropna(subset=['trade_date'])
    news_df['trade_date'] = news_df['trade_date'].apply(
        lambda d: d if isinstance(d, str) else d.strftime('%Y-%m-%d'))

    # 按交易日分组, 生成得分
    scores = {}
    grouped = news_df.groupby('trade_date')

    for trade_date_str, group in grouped:
        if trade_date_str not in dates.strftime('%Y-%m-%d').tolist():
            # 新闻归属日不在我们的日期范围内
            continue

        # 查缓存
        cache_key = (trade_date_str, symbol)
        if cache_key in cache:
            scores[trade_date_str] = cache[cache_key][0]
            cache_hits += 1
            logger.info(f'[Cache Hit] {symbol} @ {trade_date_str} '
                        f'-> score={cache[cache_key][0]:.3f}')
            continue

        # 截断新闻 (补丁 #3)
        selected = _select_top_news(group)
        lines = []
        for _, row in selected.iterrows():
            lines.append(f"[{row['pub_time']}] {row['title']}")
            content = str(row.get('content', ''))
            if content and content != 'nan' and len(content) > 10:
                lines.append(f"  摘要: {content[:200]}")

        news_text = '\n'.join(lines)

        # LLM 打分 (内置指数退避)
        result = analyze_sentiment_with_llm(
            news_text, api_key=api_key, model=model, base_url=base_url)
        score_val = result['score']
        reason = result.get('reason', '')

        logger.info(f'[LLM Call] {symbol} @ {trade_date_str} '
                    f'-> score={score_val:.3f}  reason={reason[:60]}')

        # 写入缓存 (补丁 #4)
        _append_nlp_cache(cache_path, trade_date_str, symbol, score_val, reason)
        scores[trade_date_str] = score_val

        # 速率限制: 每次 API 调用后等待，避免触发限流
        time.sleep(1.5)

    # 构建输出 Series: 覆盖所有目标日期, 无新闻日填 0.0
    date_strs = dates.strftime('%Y-%m-%d')
    values = [scores.get(d, 0.0) for d in date_strs]

    if cache_hits > 0 or len(scores) > 0:
        llm_calls = len(scores) - cache_hits
        logger.info(f'{symbol}: {cache_hits} cache hits, '
                    f'{llm_calls} LLM calls, '
                    f'{len(scores)} total days scored')

    return pd.Series(values, index=dates, name=symbol)


# ============================================================
# 统一入口
# ============================================================


def get_sentiment(prices, use_llm=False, api_key=None, model=None,
                  base_url=None):
    """获取全量情感因子面板

    Parameters
    ----------
    prices : (T × N) DataFrame
    use_llm : bool
        True = Live 模式 (AKShare + LLM)
        False = Backtest 模式 (Mock)
    api_key, model, base_url : 默认从 config.py 读取，也可显式传入覆盖

    Returns
    -------
    sentiment : (T × N) DataFrame, values ∈ [-1, 1]
    """
    if not use_llm:
        return generate_mock_sentiment(prices)

    from config import LLM_MODEL, LLM_BASE_URL, LLM_API_KEY

    if api_key is None:
        api_key = LLM_API_KEY or os.environ.get('OPENAI_API_KEY', '')
    if model is None:
        model = LLM_MODEL
    if base_url is None:
        base_url = LLM_BASE_URL
    if not api_key:
        logger.warning(f'No API key. Set LLM_API_KEY in config.py '
                       f'or OPENAI_API_KEY env var. Falling back to mock.')
        return generate_mock_sentiment(prices)

    stocks = prices.columns.tolist()
    dates = prices.index
    import os as _os
    _nlp_base = _os.path.dirname(_os.path.abspath(__file__))
    cache_path = _os.path.join(_nlp_base, 'cache', 'nlp_cache.csv')

    panel = {}
    for sym in stocks:
        logger.info(f'NLP Live: processing {sym} ...')
        panel[sym] = get_nlp_factor_series(
            sym, dates, api_key=api_key, model=model,
            base_url=base_url, cache_path=cache_path)

    sentiment = pd.DataFrame(panel, index=dates)
    logger.info(f'NLP Live sentiment panel: {sentiment.shape}')
    sentiment = desparsify_sentiment(sentiment)
    return sentiment


# ============================================================
# Mock Fallback (Backtest 模式)
# ============================================================


def desparsify_sentiment(sentiment, lookback=20):
    """NLP 信号去稀疏化：无新闻日继承历史情绪的时间衰减加权均值

    衰减权重: 最近非零日 × 0.5, 次近 × 0.25, 再次 × 0.125, 以此类推。
    所有非零日（含 LLM 直接打分和 decay 填充值）均可用于后续填充。

    Parameters
    ----------
    sentiment : (T × N) DataFrame, values ∈ [-1, 1], 0.0 = no news
    lookback : int, 回看窗口（交易日）

    Returns
    -------
    sentiment_filled : (T × N) DataFrame
    """
    filled = sentiment.copy()
    T, N = filled.shape
    n_filled = 0
    decay_weights = [0.5, 0.25, 0.125, 0.0625, 0.03125]  # sum ≈ 0.97

    for col_idx in range(N):
        col = filled.columns[col_idx]
        scores = filled[col].values
        for t in range(T):
            if abs(scores[t]) < 1e-8:
                weighted_sum = 0.0
                weight_total = 0.0
                w_idx = 0
                for look_t in range(t - 1, max(0, t - lookback) - 1, -1):
                    if abs(scores[look_t]) > 1e-8:
                        weight = decay_weights[min(w_idx, len(decay_weights) - 1)]
                        weighted_sum += scores[look_t] * weight
                        weight_total += weight
                        w_idx += 1
                        if w_idx >= len(decay_weights):
                            break
                if weight_total > 0:
                    scores[t] = weighted_sum / weight_total
                    n_filled += 1

    if n_filled > 0:
        logger.info(f'NLP de-sparsified: {n_filled} zero-score cells filled '
                    f'({n_filled / (T * N) * 100:.1f}% of panel)')
    return filled


def generate_mock_sentiment(prices, seed=42):
    """生成 Mock 情感得分 — 带趋势 + 噪声的随机游走 → tanh clip

    Parameters
    ----------
    prices : (T × N) DataFrame
    seed : int

    Returns
    -------
    sentiment : (T × N) DataFrame, values ∈ [-1, 1]
    """
    rng = np.random.default_rng(seed)
    T, N = prices.shape
    base = rng.normal(0, 0.15, (T, N)).cumsum(axis=0) * 0.3
    noise = rng.normal(0, 0.3, (T, N))
    raw = base + noise
    sentiment = pd.DataFrame(
        np.tanh(raw),
        index=prices.index,
        columns=prices.columns,
    )
    logger.info(f'Mock sentiment generated: {sentiment.shape}')
    return sentiment
