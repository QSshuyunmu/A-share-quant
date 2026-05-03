# A-Share Multi-Factor Quant Toolkit

A modular Python framework for building, validating, and analyzing multi-factor stock selection strategies on China A-shares. Provides complete data pipeline, factor engineering, ensemble modeling, and backtesting infrastructure.

**Not a ready-made trading strategy** — it's a toolkit for strategy research:

- Data pipeline: OHLCV, fundamentals, analyst reports, news sentiment, macro indicators
- 50+ configurable price/fundamental/macro factors with industry & market cap neutralization
- LGB + XGB + CatBoost + MLP → Ridge stacking ensemble
- Walk-Forward validation + full backtest engine with realistic cost modeling
- CI-ready paper trading pipeline (GitHub Actions)

## Project Structure

```
├── data_loader.py           OHLCV, market cap, north-bound capital
├── factor_builder.py        Factor computation, neutralization, assembly
├── fundamental_loader.py    Financial reports, YJKB, SUE, analyst EPS
├── macro_loader.py          Market beta, volatility proxy, industry momentum
├── nlp_processor.py         LLM-driven sentiment pipeline
├── model_trainer.py         Ensemble training (LGB+XGB+CatBoost+MLP→Ridge)
├── walkforward.py           Walk-Forward validation with IC tracking
├── backtester.py            Simple backtest engine with metrics
├── analyze_factors.py       Per-factor Rank IC analysis
├── tune_lgbm.py             Optuna hyperparameter search
├── config.py                Central configuration (template provided)
├── requirements.txt         Python dependencies
└── tests/                   Pytest test suite (29 tests)
```

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Copy config template
cp config.py config.local.py   # or copy manually

# Run factor IC analysis
python analyze_factors.py --quick

# Run Walk-Forward validation
python walkforward.py

# Run backtest (uses pre-computed predictions)
python backtester.py
```

## Feature Pipeline

```
Baostock ──→ OHLCV daily bars
AKShare ──→ Fundamentals, analyst reports, news
                │
                ▼
     ~50 configurable factors
                │
    fill_na → winsorize → z-score
    industry neutral → market cap neutral
                │
                ▼
    X = (T*S, F) feature matrix
    y = (T*S,) forward return labels
                │
                ▼
    Walk-Forward: rolling 120d train → 10d predict
    Ensemble: LGB + XGB + CatBoost + MLP → Ridge
                │
                ▼
    IC tracking → portfolio simulation → metrics
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **CSI 800 universe** | HS300 + CSI 500, ~800 largest A-shares |
| **Industry-neutral z-score** | Remove cross-industry structural bias |
| **Market cap neutralization** | Remove size effect from factor signals |
| **Walk-Forward > simple split** | Honest out-of-sample; no look-ahead |
| **Volume-based impact cost** | `impact ∝ sqrt(trade/ADV)`, not fixed |
| **Open-price execution** | Close-price execution is impossible in practice |
| **Ensemble stacking** | Combines diverse model strengths |

## Backtest Framework

Two backtest engines:

| Engine | Use Case | Features |
|--------|----------|----------|
| `backtester.py` | Quick validation | Equal-weight Top-K, commission/slippage, equity curve, Sharpe, drawdown |
| (advanced) | Production runs | Adaptive turnover, tiered sizing, volatility targeting, industry risk caps |

Pre-computed predictions (`backtest_preds.csv`) are used for fast re-runs — skip the Walk-Forward and go straight to simulation.

## Walk-Forward Validation

Walk-Forward validation with 120-day training window and 10-day prediction step:

```python
from walkforward import walk_forward_validate
result = walk_forward_validate(train_window=120, step=10, min_train=250)
print(f'IC: {result["mean_ic"]:.4f}, IR: {result["ic_ir"]:.2f}')
```

Reports: Mean IC, IC Std, Information Ratio, Win Rate, IC decay chart.

## Data Sources

| Data | Source | Update |
|------|--------|--------|
| OHLCV daily | Baostock (free, registration) | Daily |
| Index constituents | Baostock | Monthly |
| Quarterly reports | AKShare `stock_yjbb_em` | Quarterly |
| Performance bulletins | AKShare `stock_yjkb_em` | Quarterly |
| Earnings guidance | AKShare `stock_yjyg_em` | Quarterly |
| Research reports | AKShare `stock_research_report_em` | On-demand |
| North-bound capital | AKShare `stock_hsgt_individual_em` | Daily |
| News sentiment | DeepSeek / GLM-4-Flash API | Daily (CI) |
| Industry classification | Baostock | Static |

## Development

```bash
# Run tests
python -m pytest tests/ -v

# Test factor computation
python -m pytest tests/test_factors.py -v

# Generate test coverage
pip install pytest-cov
python -m pytest tests/ --cov=. --cov-report=html
```

## Related

- [AKShare](https://akshare.akfamily.xyz) — Free A-share data library
- [Baostock](http://baostock.com) — Free A-share historical data
- [Optuna](https://optuna.org) — Hyperparameter optimization framework

## License

MIT
