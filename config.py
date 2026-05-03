"""
ML 多因子选股系统 — 配置模板

使用方法：
  1. 复制本文件为 config.py
  2. 设置环境变量或直接修改下方的值
  3. 确保 cache/ 目录存在

敏感信息（API密钥）仅从环境变量读取，不硬编码。
"""
import os

# ============================================================
# 股票池
# ============================================================
STOCK_SOURCE = 'csi800'           # 'hs300' | 'csi800' | 'fixed'

STOCKS_FIXED = [
    '600519', '000858', '300750', '600036', '000001', '601318',
    '600276', '000333', '002415', '600900', '000651', '600585',
    '600030', '000725', '601012',
]

START_DATE = '2015-01-01'
END_DATE = '2026-04-27'
FORWARD_RETURN_DAYS = 5

# ============================================================
# 因子定义
# ============================================================
PRICE_FACTORS = {
    'ret_20d':  {'window': 20},
    'ma_bias_20': {'ma_window': 20},
    'ma_bias_60': {'ma_window': 60},
    'vol_20d':  {'window': 20},
    'atr_pct_14': {'window': 14},
    'rsi_14':   {'window': 14},
    'stoch_k_14': {'window': 14},
    'adx_14':   {'window': 14},
    'aroon_up_25': {'window': 25},
    'turnover_5d': {'window': 5},
    'volume_ratio_5': {'window': 5},
    'hl_ratio_20': {'window': 20},
    'north_flow_20d': {'window': 20},
    'north_holding_pct': {'window': 1},
    'north_flow_accel': {'window': 5},
    'skew_20d': {'window': 20},
    'kurt_20d': {'window': 20},
    'amihud_iliq_20d': {'window': 20},
    'ret_60d': {'window': 60},
    'ma_bias_120': {'ma_window': 120},
    'rsi_vol_cross': {'cross': ('rsi_14', 'vol_20d')},
    'aroon_turnover_cross': {'cross': ('aroon_up_25', 'turnover_5d')},
}

# ============================================================
# LLM / NLP (从环境变量读取)
# ============================================================
NLP_ENABLED = False
LLM_MODEL = os.environ.get('LLM_MODEL', 'deepseek-v4-flash')
LLM_BASE_URL = os.environ.get('LLM_BASE_URL', 'https://api.deepseek.com/v1')
LLM_API_KEY = os.environ.get('LLM_API_KEY', '')

# ============================================================
# 模型参数
# ============================================================
LGBM_PARAMS = {
    'n_estimators': 200, 'learning_rate': 0.05,
    'num_leaves': 31, 'max_depth': -1,
    'min_child_samples': 20, 'subsample': 0.8,
    'colsample_bytree': 0.8, 'reg_alpha': 0.1,
    'reg_lambda': 0.1, 'random_state': 42,
    'n_jobs': -1, 'verbose': -1,
}
TRAIN_RATIO = 0.7
ENSEMBLE_ENABLED = True
USE_LAMBDARANK = True
LAMBDARANK_EVAL_AT = [5]

# ============================================================
# 交易参数
# ============================================================
TOP_K = 20
REBALANCE_DAYS = 10
START_CASH = 1_000_000
EXECUTION_PRICE = 'open'
COST_TIER = 'baseline'
COST_TIERS = {
    'baseline':   {'COMMISSION': 0.0003, 'SLIPPAGE': 0.0010, 'MARKET_IMPACT': 0.002},
    'strict':     {'COMMISSION': 0.0005, 'SLIPPAGE': 0.0015, 'MARKET_IMPACT': 0.003},
    'optimistic': {'COMMISSION': 0.0001, 'SLIPPAGE': 0.0005, 'MARKET_IMPACT': 0.001},
}
COMMISSION = COST_TIERS[COST_TIER]['COMMISSION']
SLIPPAGE = COST_TIERS[COST_TIER]['SLIPPAGE']
MARKET_IMPACT = COST_TIERS[COST_TIER]['MARKET_IMPACT']
FUNDAMENTAL_ENABLED = True
MACRO_ENABLED = True
VOL_ADJUSTED_LABEL = True

# ============================================================
# 路径（自动适配本地/CI）
# ============================================================
import os as _os
_BASE = _os.path.dirname(_os.path.abspath(__file__)) if '__file__' in dir() else '.'
CACHE_DIR = _os.path.join(_BASE, 'cache')
REPORT_DIR = _os.path.join(_BASE, 'reports')
_os.makedirs(CACHE_DIR, exist_ok=True)
_os.makedirs(REPORT_DIR, exist_ok=True)


# ============================================================
# 交叉因子定义
# ============================================================
CROSS_DOMAIN_FACTORS = {
    'fund_roe_vol_cross': ('fund_roe', 'vol_20d'),
    'fund_eps_mom_cross': ('fund_eps', 'ret_20d'),
    'fund_gm_vol_cross': ('fund_gross_margin', 'vol_20d'),
}
