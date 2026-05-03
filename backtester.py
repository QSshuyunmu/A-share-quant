"""ML多因子选股系统 —— 回测引擎

基于每日模型预测得分，横截面排序选 Top-K 股票等权持有。
包含千分之二双边交易摩擦、换手率追踪、累计收益率/最大回撤/夏普比率。
"""

import logging
import numpy as np
import pandas as pd
from config import TOP_K, START_CASH, COMMISSION, SLIPPAGE, CACHE_DIR

logger = logging.getLogger('backtester')


def prepare_predictions(y_pred, prices):
    """将模型预测 (Series, MultiIndex) 转换为每日 (date x stock) 宽表"""
    pred_wide = y_pred.unstack('stock')
    common_stocks = prices.columns.intersection(pred_wide.columns)
    common_dates = prices.index.intersection(pred_wide.index)
    pred_wide = pred_wide.loc[common_dates, common_stocks].sort_index()
    logger.info(f'Predictions: {pred_wide.shape[0]} days x '
                f'{pred_wide.shape[1]} stocks')
    return pred_wide


def run_backtest(pred_wide, prices, returns, top_k=None, start_cash=None,
                 commission=None, slippage=None):
    """日频 Top-K 等权轮动回测"""
    if top_k is None:
        top_k = TOP_K
    if start_cash is None:
        start_cash = START_CASH
    if commission is None:
        commission = COMMISSION
    if slippage is None:
        slippage = SLIPPAGE

    stocks = prices.columns.intersection(pred_wide.columns).tolist()
    dates = pred_wide.index.tolist()
    T = len(dates)
    k = min(top_k, len(stocks))

    w = np.zeros(len(stocks))
    w_list = []
    equity = np.ones(T) * start_cash
    turnover_list = []
    topk_list = []
    cash_ratios = []  # 新增：每日现金比例跟踪

    for t in range(T):
        today = dates[t]
        N = len(stocks)
        r_today = returns.loc[today, stocks].fillna(0.0).values

        w_after_ret = w * (1.0 + r_today)
        port_ret = w_after_ret.sum() - 1.0
        if w_after_ret.sum() > 0:
            w_after_ret = w_after_ret / w_after_ret.sum()
        else:
            w_after_ret = np.zeros_like(w)

        score = pred_wide.loc[today, stocks].fillna(-np.inf).values
        top_idx = np.argsort(score)[::-1][:k]
        w_new = np.zeros(N)
        w_new[top_idx] = 1.0 / k

        turnover = np.abs(w_new - w_after_ret).sum() / 2.0
        cost_rate = turnover * commission * 2 + turnover * slippage
        net_ret = port_ret - cost_rate
        equity[t] = equity[t - 1] * (1.0 + net_ret) if t > 0 else start_cash

        w = w_new

        w_series = pd.Series(w, index=stocks)
        w_list.append(w_series)
        turnover_list.append(turnover)
        topk_list.append([stocks[i] for i in top_idx])

        # 现金比例 = (1 - 实际持仓权重) 的近似
        invested = w_new.sum()
        cash_ratios.append(1.0 - invested)

    equity_s = pd.Series(equity, index=dates, name='equity')
    weights_df = pd.DataFrame(w_list, index=dates)
    turnover_s = pd.Series(turnover_list, index=dates, name='turnover')

    result = {
        'equity': equity_s,
        'weights': weights_df,
        'turnover': turnover_s,
        'topk': topk_list,
        'dates': dates,
        'avg_cash_ratio': np.mean(cash_ratios),
    }

    return result


def compute_benchmark(returns, stocks, start_cash):
    """等权买入持有基准"""
    eq_rets = returns[stocks].mean(axis=1)
    return (1.0 + eq_rets).cumprod() * start_cash


def compute_metrics(equity_curve, periods_per_year=252):
    """计算核心风险指标"""
    v = equity_curve.values
    rets = v[1:] / v[:-1] - 1.0
    rets = rets[~np.isnan(rets)]
    if len(rets) < 2:
        return {}

    total_ret = v[-1] / v[0] - 1.0
    n = len(rets)
    ann_ret = (1.0 + total_ret) ** (periods_per_year / n) - 1.0
    ann_vol = np.std(rets) * np.sqrt(periods_per_year) if len(rets) > 1 else 0.0
    sharpe = (ann_ret - 0.02) / ann_vol if ann_vol > 0 else 0.0

    peak = np.maximum.accumulate(v)
    dd = (v - peak) / peak
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0.0

    return {
        'total_return': total_ret * 100,
        'annual_return': ann_ret * 100,
        'annual_volatility': ann_vol * 100,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd * 100,
        'calmar_ratio': calmar,
    }


def plot_equity_curve(result, benchmark_equity, save_path=None):
    """策略 vs 基准资金曲线 + 回撤 + 换手率"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter

    if save_path is None:
        save_path = f'{CACHE_DIR}/backtest_equity.png'

    dates = result['dates']
    eq = result['equity']
    bm = benchmark_equity.loc[dates]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12),
                                         gridspec_kw={'height_ratios': [2, 1, 1]})

    ax1.plot(dates, eq.values / 1e4, 'b-', lw=2, label='ML Factor Strategy')
    ax1.plot(dates, bm.values / 1e4, 'gray', lw=1.2, ls='--',
             label='Equal-Weight Benchmark')
    ax1.set_ylabel('Equity (10k CNY)')
    ax1.set_title('ML Multi-Factor Strategy — Equity Curve', fontweight='bold', fontsize=13)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha='right')

    dd_s = (eq / eq.cummax() - 1) * 100
    dd_b = (bm / bm.cummax() - 1) * 100
    ax2.fill_between(dates, 0, dd_s, color='red', alpha=0.3, label=f'Strategy (max={dd_s.min():.1f}%)')
    ax2.fill_between(dates, 0, dd_b, color='gray', alpha=0.2, label=f'Benchmark (max={dd_b.min():.1f}%)')
    ax2.set_ylabel('Drawdown (%)')
    ax2.legend(loc='lower left')
    ax2.grid(True, alpha=0.3)

    to = result['turnover']
    ax3.fill_between(dates, 0, to * 100, color='orange', alpha=0.5)
    ax3.axhline(y=to.mean() * 100, color='red', ls='--',
                label=f'Avg: {to.mean()*100:.1f}%')
    ax3.set_ylabel('Turnover (%)')
    ax3.set_xlabel('Date')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax2.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    ax3.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha='right')
    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=30, ha='right')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    logger.info(f'Chart saved to: {save_path}')


def print_summary(metrics_strat, metrics_bm, result):
    """打印回测对比摘要"""
    print('\n' + '=' * 60)
    print('  BACKTEST RESULTS')
    print('=' * 60)
    print(f'  {"Metric":<20} {"Strategy":>12} {"Benchmark":>12}')
    print('  ' + '-' * 44)

    for key, fmt, label in [
        ('total_return', '{:.2f}%', 'Total Return'),
        ('annual_return', '{:.2f}%', 'Annual Return'),
        ('annual_volatility', '{:.2f}%', 'Ann. Volatility'),
        ('sharpe_ratio', '{:.2f}', 'Sharpe Ratio'),
        ('max_drawdown', '{:.2f}%', 'Max Drawdown'),
        ('calmar_ratio', '{:.2f}', 'Calmar Ratio'),
    ]:
        vs = metrics_strat.get(key, 0)
        vb = metrics_bm.get(key, 0)
        print(f'  {label:<20} {fmt.format(vs):>12} {fmt.format(vb):>12}')

    avg_cash = result.get('avg_cash_ratio', 0)
    print(f'  {"Avg Cash Ratio":<20} {avg_cash*100:>11.1f}% {"N/A":>12}')

    print('=' * 60)
    print(f'  Top-K = {TOP_K} | Commission = {COMMISSION*100:.2f}% '
          f'| Slippage = {SLIPPAGE*100:.2f}%')
    print(f'  Period: {result["dates"][0].date()} ~ {result["dates"][-1].date()}')
    print(f'  Avg Turnover: {result["turnover"].mean()*100:.1f}% per day')
    print('=' * 60)


def run_full_backtest(y_pred_test, y_test, prices, returns):
    """完整回测流水线"""
    pred_wide = prepare_predictions(y_pred_test, prices)

    result = run_backtest(pred_wide, prices, returns)

    stocks = pred_wide.columns
    bm = compute_benchmark(returns, stocks, START_CASH)

    metrics_strat = compute_metrics(result['equity'])
    metrics_bm = compute_metrics(bm)

    print_summary(metrics_strat, metrics_bm, result)
    plot_equity_curve(result, bm)

    return result, metrics_strat, metrics_bm
