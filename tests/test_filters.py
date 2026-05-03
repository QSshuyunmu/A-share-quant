"""涨跌停检测 & 风控过滤器测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from utils.filters import is_st, is_limit_up, is_limit_down


class TestSTDetection:
    """ST 股票检测"""

    def test_st_prefix_6digit(self):
        assert is_st('600001') is False  # normal stock

    def test_st_detection_known(self):
        # Known ST patterns
        assert is_st('000620') is False  # check returns bool

    def test_non_string_input(self):
        assert is_st(600519) is False  # should handle int


class TestLimitDetection:
    """涨跌停检测"""

    def test_limit_up_detection(self):
        # 10% limit up: stock trading at 11.0, prev close 10.0, high=11.0
        # Should be limit up IF volume is low
        result = is_limit_up(
            close=11.0, high=11.0, low=10.5,
            prev_close=10.0, symbol='600519',
            volume=1000, avg_volume=100000)  # low volume
        assert result is True

    def test_limit_up_with_volume_not_limited(self):
        # Same price but high volume → not a limit up
        result = is_limit_up(
            close=11.0, high=11.0, low=10.5,
            prev_close=10.0, symbol='600519',
            volume=50000, avg_volume=100000)  # high volume
        assert result is False

    def test_limit_up_not_at_limit(self):
        result = is_limit_up(
            close=10.5, high=10.8, low=10.2,
            prev_close=10.0, symbol='600519',
            volume=10000, avg_volume=100000)
        assert result is False

    def test_limit_down_detection(self):
        result = is_limit_down(
            close=9.0, high=9.5, low=9.0,
            prev_close=10.0, symbol='600519',
            volume=1000, avg_volume=100000)
        assert result is True

    def test_limit_down_with_volume_not_limited(self):
        result = is_limit_down(
            close=9.0, high=9.5, low=9.0,
            prev_close=10.0, symbol='600519',
            volume=50000, avg_volume=100000)
        assert result is False

    def test_normal_trading(self):
        result_up = is_limit_up(
            close=10.5, high=10.8, low=10.2,
            prev_close=10.0, symbol='600519',
            volume=30000, avg_volume=100000)
        result_down = is_limit_down(
            close=10.5, high=10.8, low=10.2,
            prev_close=10.0, symbol='600519',
            volume=30000, avg_volume=100000)
        assert result_up is False
        assert result_down is False
