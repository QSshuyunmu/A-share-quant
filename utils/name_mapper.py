"""股票名称映射 — Baostock 单次登录批量查询 + 内存缓存"""

import logging

logger = logging.getLogger('name_mapper')

_cache = {}


def get_stock_name(code):
    """获取股票中文名称（单次查询，带缓存）。"""
    from config import normalize_code
    code = normalize_code(code)
    if code in _cache:
        return _cache[code]

    try:
        import baostock as bs
        prefix = 'sh' if code.startswith(('6', '688')) else 'sz'
        bs.login()
        rs = bs.query_stock_basic(code=f'{prefix}.{code}')
        if rs.error_code == '0' and rs.next():
            name = rs.get_row_data()[1]
        else:
            name = code
        try:
            bs.logout()
        except Exception:
            pass
    except Exception:
        name = code

    _cache[code] = name
    return name


def warmup_cache(codes):
    """批量预加载——单次 Baostock 登录完成所有查询"""
    _already = set(_cache.keys())
    needed = [c for c in codes if c not in _already]
    if not needed:
        return

    logger.info(f'Loading stock names for {len(needed)} stocks ...')
    try:
        import baostock as bs
        bs.login()
        count = 0
        for code in needed:
            try:
                prefix = 'sh' if code.startswith(('6', '688')) else 'sz'
                rs = bs.query_stock_basic(code=f'{prefix}.{code}')
                if rs.error_code == '0' and rs.next():
                    _cache[code] = rs.get_row_data()[1]
                else:
                    _cache[code] = code
                count += 1
            except Exception:
                _cache[code] = code
                count += 1
            if count % 50 == 0:
                logger.info(f'  {count}/{len(needed)} names loaded')
        try:
            bs.logout()
        except Exception:
            pass
    except Exception as e:
        logger.warning(f'Baostock name cache warmup failed: {e}')
        for code in needed:
            _cache.setdefault(code, code)

    logger.info(f'Stock name cache ready: {len(_cache)} entries')
