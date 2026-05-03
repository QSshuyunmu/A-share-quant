"""申万/证监会行业映射 — Baostock 单次查询 + CSV 持久化缓存"""

import csv
import logging
import os

logger = logging.getLogger('industry_mapper')

_cache = None  # {code: industry_name}
_CACHE_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                          'cache', 'industry_map.csv')


def get_industry_map():
    """获取全市场股票→行业映射字典

    Returns:
        dict: {code: '银行', '600519': '食品饮料', ...}
        以及 industry_groups: {行业名: [code1, code2, ...]}
    """
    global _cache
    if _cache is not None:
        return _cache

    mapping = {}
    groups = {}

    # 优先从 CSV 缓存读取
    if os.path.exists(_CACHE_CSV):
        try:
            with open(_CACHE_CSV, 'r', encoding='utf-8') as f:
                for row in csv.DictReader(f):
                    code = row['code']
                    ind = row['industry']
                    mapping[code] = ind
                    groups.setdefault(ind, []).append(code)
            if len(mapping) > 100:
                _cache = {'map': mapping, 'groups': groups}
                logger.info(f'Industry map from CSV: {len(mapping)} stocks, '
                            f'{len(groups)} industries')
                return _cache
        except Exception:
            pass

    # CSV 不存在或损坏，从 Baostock 下载
    try:
        import baostock as bs
        bs.login()
        rs = bs.query_stock_industry()
        while (rs.error_code == '0') and rs.next():
            row = rs.get_row_data()
            code = row[1].replace('sh.', '').replace('sz.', '')
            # 取简化行业名（去掉 C39 等前缀码）
            ind_raw = row[3] if row[3] else row[4]
            if not ind_raw:
                ind_raw = '其他'
            # 去掉证监会行业分类前缀如 C39/J66/G56
            import re
            cleaned = re.sub(r'^[A-Z]\d{2}', '', ind_raw) if ind_raw else '其他'
            cleaned = cleaned.strip()
            if not cleaned:
                cleaned = ind_raw
            mapping[code] = cleaned
            groups.setdefault(cleaned, []).append(code)
        try:
            bs.logout()
        except Exception:
            pass

        # 持久化到 CSV
        if mapping:
            os.makedirs(os.path.dirname(_CACHE_CSV), exist_ok=True)
            with open(_CACHE_CSV, 'w', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['code', 'industry'])
                for code, ind in sorted(mapping.items()):
                    writer.writerow([code, ind])
            logger.info(f'Industry map saved to {_CACHE_CSV}')
    except Exception as e:
        logger.warning(f'Industry map failed: {e}')

    _cache = {'map': mapping, 'groups': groups}
    logger.info(f'Industry map: {len(mapping)} stocks, {len(groups)} industries')
    return _cache


def get_industry(code):
    """获取单只股票行业名"""
    d = get_industry_map()
    return d['map'].get(code, '其他')
