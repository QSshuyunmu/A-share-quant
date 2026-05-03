"""因子计算正确性测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

from config import normalize_code
from factor_builder import (
    _rolling_return, _ma_bias, _rolling_rsi, _rolling_volatility,
    _rolling_skew, _rolling_kurt, _atr_pct, _stoch_k,
)


def test_normalize_code_int():
    assert normalize_code(1) == '000001'
    assert normalize_code(62) == '000062'


def test_normalize_code_str():
    assert normalize_code('1') == '000001'
    assert normalize_code('000001') == '000001'
    assert normalize_code('sh.600519') == '600519'
    assert normalize_code('sz.000858') == '000858'
    assert normalize_code('SH.600036') == '600036'
    assert normalize_code(' 000001 ') == '000001'


def test_normalize_code_mixed():
    assert normalize_code('sh.1') == '000001'
    assert normalize_code('sz.62') == '000062'


class TestPriceFactors:
    """量价因子计算正确性"""

    @classmethod
    def setup_class(cls):
        rng = np.random.default_rng(42)
        T, N = 200, 10
        cls.prices = pd.DataFrame(
            10 + rng.normal(0.001, 0.02, (T, N)).cumsum(axis=0),
            index=pd.date_range('2024-01-01', periods=T, freq='B'),
            columns=[f'{600000 + i}' for i in range(N)],
        )
        cls.returns = cls.prices.pct_change()
        cls.highs = cls.prices * (1 + np.abs(rng.normal(0, 0.01, (T, N))))
        cls.lows = cls.prices * (1 - np.abs(rng.normal(0, 0.01, (T, N))))
        cls.opens = cls.prices.shift(1).fillna(cls.prices)

    def test_rolling_return_shape(self):
        ret5 = _rolling_return(self.prices, 5)
        assert ret5.shape == self.prices.shape

    def test_rolling_return_first_window_nan(self):
        ret5 = _rolling_return(self.prices, 5)
        assert ret5.iloc[:4].isna().all().all()

    def test_ma_bias_range(self):
        bias = _ma_bias(self.prices, 20)
        assert bias.shape == self.prices.shape

    def test_rsi_range(self):
        rsi = _rolling_rsi(self.prices, 14)
        valid = rsi.dropna()
        assert (valid >= 0).all().all()
        assert (valid <= 100).all().all()

    def test_volatility_positive(self):
        vol = _rolling_volatility(self.returns, 20)
        valid = vol.dropna()
        assert (valid >= 0).all().all()

    def test_skew_kurt(self):
        skew = _rolling_skew(self.returns, 20)
        kurt = _rolling_kurt(self.returns, 20)
        assert skew.shape == self.prices.shape
        assert kurt.shape == self.prices.shape

    def test_atr_pct_positive(self):
        atr = _atr_pct(self.highs, self.lows, self.prices, 14)
        valid = atr.dropna()
        assert (valid >= 0).all().all()

    def test_stoch_k_range(self):
        stoch = _stoch_k(self.highs, self.lows, self.prices, 14)
        valid = stoch.dropna()
        assert (valid >= 0).all().all()
        assert (valid <= 100).all().all()


class TestConfigValidation:
    """配置自检"""

    def test_config_imports_cleanly(self):
        import config
        assert config.TOP_K > 0
        assert config.START_CASH > 0
        assert config.COMMISSION >= 0
        assert config.SLIPPAGE >= 0
        assert config.FORWARD_RETURN_DAYS >= 1
        assert 0 < config.TRAIN_RATIO < 1
        assert config.STOCK_SOURCE in ('hs300', 'csi800', 'fixed')
        assert config.EXECUTION_PRICE in ('close', 'open')
        assert isinstance(config.LGBM_PARAMS, dict)
        assert 'n_estimators' in config.LGBM_PARAMS
