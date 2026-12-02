"""Bi-directional option & underlying futures symbol parser and mapper.

Handles all 5 Chinese commodity exchanges cleanly:
- SHFE / INE: lowercase product + 4-digit YYMM + C/P + strike, e.g. SHFE.ag2606C8000, INE.sc2606P550
- DCE / GFEX: lowercase product + 4-digit YYMM + -C-/-P- + strike, e.g. DCE.m2605-C-2800, GFEX.lc2605-P-75000
- CZCE: UPPERCASE product + 3-digit YMM + C/P + strike, e.g. CZCE.SA605C1500 (or serial MS)
- CTP / ctpbee local_symbol: <CONTRACT>.<EXCHANGE>, e.g. SA605C1500.CZCE, m2605-C-2800.DCE
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Optional

from .config import COMMODITY_SPECS


# Matches optional "<EXCHANGE>." prefix or ".<EXCHANGE>" suffix around option contract code
_OPT_RE = re.compile(
    r"^(?:(?P<ex_pre>[A-Za-z]+)\.)?"
    r"(?P<prod>[A-Za-z]+)(?P<ym>\d{3,4})(?P<serial>MS)?"
    r"(?P<sep>-?)(?P<right>[CPcp])(?P=sep)(?P<strike>\d+(?:\.\d+)?)"
    r"(?:\.(?P<ex_suf>[A-Za-z]+))?$"
)

_FUT_RE = re.compile(
    r"^(?:(?P<ex_pre>[A-Za-z]+)\.)?"
    r"(?P<prod>[A-Za-z]+)(?P<ym>\d{3,4})"
    r"(?:\.(?P<ex_suf>[A-Za-z]+))?$"
)

_LOWERCASE_EXCHANGES = {"SHFE", "INE", "DCE", "GFEX"}
_HYPHEN_EXCHANGES = {"DCE", "GFEX"}


@dataclass(frozen=True)
class ParsedOption:
    exchange: str          # SHFE | INE | DCE | CZCE | GFEX
    product: str           # Native exchange case: 'ag', 'm', 'SA', 'lc', etc.
    ym: str                # Native exchange year-month: '2606' or '605' for CZCE
    right: str             # 'C' or 'P'
    strike: float          # Numeric strike
    strike_str: str        # Original clean strike text (preserves integer vs decimal)
    serial: str = ""       # 'MS' if serial monthly option, else ''

    @property
    def underlying_contract(self) -> str:
        return f"{self.product}{self.ym}"

    @property
    def series_id(self) -> str:
        return f"{self.product}{self.ym}{self.serial}"

    @property
    def native_contract(self) -> str:
        sep = "-" if self.exchange in _HYPHEN_EXCHANGES else ""
        return f"{self.product}{self.ym}{self.serial}{sep}{self.right}{sep}{self.strike_str}"

    @property
    def tq_symbol(self) -> str:
        return f"{self.exchange}.{self.native_contract}"

    @property
    def tq_underlying(self) -> str:
        return f"{self.exchange}.{self.underlying_contract}"

    @property
    def ctpbee_symbol(self) -> str:
        return f"{self.native_contract}.{self.exchange}"

    @property
    def ctpbee_underlying(self) -> str:
        return f"{self.underlying_contract}.{self.exchange}"


_PLACEHOLDER_EXCHANGES = {"CTP", "CTPBEE"}


def _infer_exchange(product: str, explicit_ex: str = "") -> str:
    if explicit_ex:
        ex = explicit_ex.upper()
        if ex not in _PLACEHOLDER_EXCHANGES:
            if ex == "SHFE_INE":
                spec = COMMODITY_SPECS.get(product.upper())
                return spec.exchange if spec else "SHFE"
            return ex
    spec = COMMODITY_SPECS.get(product.upper())
    if spec:
        return spec.exchange
    return "CZCE" if product.isupper() else "SHFE"


def _normalize_product_case(product: str, exchange: str) -> str:
    if exchange == "CZCE":
        return product.upper()
    if exchange in _LOWERCASE_EXCHANGES:
        return product.lower()
    return product


def _clean_strike_str(strike_raw: str) -> str:
    val = float(strike_raw)
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:g}"


def parse_option_symbol(symbol: str, default_exchange: str = "") -> Optional[ParsedOption]:
    """Parse TqSdk, raw exchange, or ctpbee option symbol into canonical ParsedOption."""
    if not symbol or not isinstance(symbol, str):
        return None
    s = symbol.strip()
    m = _OPT_RE.fullmatch(s)
    if not m:
        return None
    ex_raw = m.group("ex_pre") or m.group("ex_suf") or default_exchange
    prod_raw = m.group("prod")
    exchange = _infer_exchange(prod_raw, ex_raw)
    product = _normalize_product_case(prod_raw, exchange)
    ym = m.group("ym")
    serial = m.group("serial") or ""
    right = m.group("right").upper()
    strike_raw = m.group("strike")
    return ParsedOption(
        exchange=exchange,
        product=product,
        ym=ym,
        right=right,
        strike=float(strike_raw),
        strike_str=_clean_strike_str(strike_raw),
        serial=serial,
    )


def parse_futures_symbol(symbol: str, default_exchange: str = "") -> Optional[tuple[str, str, str]]:
    """Return (exchange, product, contract_code) for a futures symbol."""
    if not symbol or not isinstance(symbol, str):
        return None
    m = _FUT_RE.fullmatch(symbol.strip())
    if not m:
        return None
    ex_raw = m.group("ex_pre") or m.group("ex_suf") or default_exchange
    prod_raw = m.group("prod")
    exchange = _infer_exchange(prod_raw, ex_raw)
    product = _normalize_product_case(prod_raw, exchange)
    ym = m.group("ym")
    return exchange, product, f"{product}{ym}"


def to_tq_symbol(symbol: str, default_exchange: str = "") -> str:
    opt = parse_option_symbol(symbol, default_exchange)
    if opt:
        return opt.tq_symbol
    fut = parse_futures_symbol(symbol, default_exchange)
    if fut:
        ex, _, code = fut
        return f"{ex}.{code}"
    raise ValueError(f"Unrecognized instrument symbol: {symbol!r}")


def to_ctpbee_symbol(symbol: str, default_exchange: str = "") -> str:
    opt = parse_option_symbol(symbol, default_exchange)
    if opt:
        return opt.ctpbee_symbol
    fut = parse_futures_symbol(symbol, default_exchange)
    if fut:
        ex, _, code = fut
        return f"{code}.{ex}"
    raise ValueError(f"Unrecognized instrument symbol: {symbol!r}")
