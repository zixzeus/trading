"""Global immutable configuration & commodity contract specification registry."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
from typing import Dict, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LAKE_DIR = REPO_ROOT / "data" / "parquet_lake"
DEFAULT_STATE_DIR = REPO_ROOT / "options" / "quant_system" / "runtime_state"


@dataclass(frozen=True)
class VarietySpec:
    exchange: str
    product: str
    name_cn: str
    sector: str
    multiplier: float
    option_tick: float
    future_tick: float
    fee_per_lot: float = 1.5  # Conservative per-lot single-side option fee (RMB)
    style: str = "American"


# Comprehensive registry covering ~55 Chinese commodity option varieties across 5 exchanges.
# Used as fast fallback when offline and cross-verified against TqSdk query_symbol_info.
_RAW_SPECS = [
    # SHFE - Precious & Base Metals, Ferrous, Energy/Chem
    VarietySpec("SHFE", "au", "黄金", "贵金属", 1000.0, 0.02, 0.02, 2.0),
    VarietySpec("SHFE", "ag", "白银", "贵金属", 15.0, 0.5, 1.0, 1.5),
    VarietySpec("SHFE", "cu", "沪铜", "有色", 5.0, 2.0, 10.0, 2.5),
    VarietySpec("SHFE", "al", "沪铝", "有色", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "zn", "沪锌", "有色", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "pb", "沪铅", "有色", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "ni", "沪镍", "有色", 1.0, 2.0, 10.0, 1.5),
    VarietySpec("SHFE", "sn", "沪锡", "有色", 1.0, 2.0, 10.0, 1.5),
    VarietySpec("SHFE", "ao", "氧化铝", "有色", 20.0, 0.5, 1.0, 1.5),
    VarietySpec("SHFE", "ad", "铸造铝合金", "有色", 10.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "rb", "螺纹钢", "黑色", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("SHFE", "hc", "热轧卷板", "黑色", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("SHFE", "ss", "不锈钢", "有色", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "ru", "天然橡胶", "能化", 10.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "br", "丁二烯橡胶", "能化", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("SHFE", "bu", "沥青", "能化", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("SHFE", "fu", "燃料油", "能化", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("SHFE", "sp", "纸浆", "能化", 10.0, 0.5, 2.0, 1.5),
    # INE
    VarietySpec("INE", "sc", "原油", "能化", 1000.0, 0.05, 0.1, 5.0),
    VarietySpec("INE", "bc", "国际铜", "有色", 5.0, 2.0, 10.0, 2.5),
    # DCE - Agriculture, Ferrous, Energy/Chem
    VarietySpec("DCE", "m", "豆粕", "农产品", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "y", "豆油", "农产品", 10.0, 0.5, 2.0, 1.5),
    VarietySpec("DCE", "p", "棕榈油", "农产品", 10.0, 0.5, 2.0, 1.5),
    VarietySpec("DCE", "a", "豆一", "农产品", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("DCE", "b", "豆二", "农产品", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("DCE", "c", "玉米", "农产品", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "cs", "玉米淀粉", "农产品", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "jd", "鸡蛋", "农产品", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("DCE", "lh", "生猪", "农产品", 16.0, 2.5, 5.0, 3.0),
    VarietySpec("DCE", "lg", "原木", "农产品", 90.0, 0.2, 0.5, 1.5),
    VarietySpec("DCE", "i", "铁矿石", "黑色", 100.0, 0.1, 0.5, 2.0),
    VarietySpec("DCE", "pg", "液化石油气", "能化", 20.0, 0.2, 1.0, 1.5),
    VarietySpec("DCE", "l", "聚乙烯", "能化", 5.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "v", "聚氯乙烯", "能化", 5.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "pp", "聚丙烯", "能化", 5.0, 0.5, 1.0, 1.0),
    VarietySpec("DCE", "eg", "乙二醇", "能化", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("DCE", "eb", "苯乙烯", "能化", 5.0, 0.5, 1.0, 1.5),
    VarietySpec("DCE", "bz", "纯苯", "能化", 30.0, 0.5, 1.0, 1.5),
    # CZCE - Energy/Chem, Building Materials, Agriculture, Ferrous
    VarietySpec("CZCE", "SA", "纯碱", "能化", 20.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "FG", "玻璃", "能化", 20.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "MA", "甲醇", "能化", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("CZCE", "TA", "PTA", "能化", 5.0, 0.5, 2.0, 1.0),
    VarietySpec("CZCE", "SH", "烧碱", "能化", 30.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "PX", "对二甲苯", "能化", 5.0, 0.5, 2.0, 1.5),
    VarietySpec("CZCE", "PF", "短纤", "能化", 5.0, 0.5, 2.0, 1.5),
    VarietySpec("CZCE", "PR", "瓶片", "能化", 15.0, 0.5, 2.0, 1.5),
    VarietySpec("CZCE", "UR", "尿素", "能化", 20.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "ZC", "动力煤", "黑色", 100.0, 0.1, 0.2, 5.0),
    VarietySpec("CZCE", "SF", "硅铁", "黑色", 5.0, 1.0, 2.0, 1.5),
    VarietySpec("CZCE", "SM", "锰硅", "黑色", 5.0, 1.0, 2.0, 1.5),
    VarietySpec("CZCE", "SR", "白糖", "农产品", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "CF", "棉花", "农产品", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("CZCE", "OI", "菜籽油", "农产品", 10.0, 0.5, 1.0, 1.5),
    VarietySpec("CZCE", "RM", "菜籽粕", "农产品", 10.0, 0.5, 1.0, 1.0),
    VarietySpec("CZCE", "PK", "花生", "农产品", 5.0, 0.5, 2.0, 1.5),
    VarietySpec("CZCE", "AP", "苹果", "农产品", 10.0, 0.5, 1.0, 2.0),
    VarietySpec("CZCE", "CJ", "红枣", "农产品", 5.0, 1.0, 5.0, 2.0),
    # GFEX - New Energy Metals
    VarietySpec("GFEX", "lc", "碳酸锂", "新能源", 1.0, 10.0, 20.0, 1.5),
    VarietySpec("GFEX", "si", "工业硅", "新能源", 5.0, 1.0, 5.0, 1.5),
    VarietySpec("GFEX", "ps", "多晶硅", "新能源", 3.0, 2.0, 5.0, 1.5),
]

COMMODITY_SPECS: Dict[str, VarietySpec] = {s.product.upper(): s for s in _RAW_SPECS}


def get_variety_spec(product: str, exchange: str = "") -> VarietySpec:
    key = product.upper()
    if key in COMMODITY_SPECS:
        return COMMODITY_SPECS[key]
    return VarietySpec(
        exchange=exchange or "UNKNOWN",
        product=product,
        name_cn=product,
        sector="其他",
        multiplier=10.0,
        option_tick=0.5,
        future_tick=1.0,
        fee_per_lot=1.5,
        style="American",
    )


@dataclass(frozen=True)
class LiquidityConfig:
    """Dynamic full-market liquidity gates (zero hardcoded variety whitelist)."""
    min_series_volume: int = 500       # Minimum total option volume in the (underlying, expiry) chain
    min_series_oi: int = 1200          # Minimum total option open interest in the chain
    min_contract_volume: int = 30      # Minimum daily volume for candidate contract
    min_contract_oi: int = 50          # Minimum open interest for candidate contract
    min_tick_multiple: float = 4.0     # Price must strictly exceed 4 * option_tick (no 1-tick lottery noise)
    max_relative_spread: float = 0.22  # Live bid-ask relative spread cap for OTM options (<= 22%)
    max_spread_ticks: int = 6          # Always permit <= 6 option ticks bid-ask spread on cheap OTM options
    min_book_depth: int = 1            # Live order book top-level depth floor (SimNow often quotes 1 lot)
    max_volume_participation: float = 0.25  # Max order size <= 25% of effective contract liquidity


@dataclass(frozen=True)
class StrategyConfig:
    """Valuation, DTE x Delta selection bucket, entry resonance, scaling, and exit settings."""
    valuation_model: str = "M3_DualResonance"  # M0_Legacy | M1_SmileOnly | M2_VRPConeOnly | M3_DualResonance | M4_TripleResonance
    risk_free_rate: float = 0.02
    # Layer 1: Time-series VRP / Volatility Cone parameters
    rv_window: int = 20
    cone_lookback: int = 120
    max_iv_rank: float = 0.80          # Reject extremely expensive overall IV chains
    max_vrp_ratio: float = 1.25        # IV_ATM / RV_20 ceiling for M2 / M3 / M4
    # Layer 2: Cross-sectional smile & convexity parameters
    min_smile_peers: int = 6
    max_smile_peers: int = 12
    min_each_side: int = 2
    min_composite_score: float = 0.10
    top_k_per_day: int = 8             # Max new positions opened per day across whole market
    one_per_underlying: bool = True
    # Layer 3 (AKShare >= 1.20.73): Physical Inventory + Term-Structure Carry + OI Flow Resonance
    fundamental_weight: float = 0.22       # Directional fundamental resonance tilt on alpha_score
    fundamental_veto_floor: float = -0.25  # Block trades fighting extreme carry + inventory + OI headwinds
    # Contract DTE x |Delta| bucket (Strictly OTM options: low per-lot premium cost, high convexity)
    dte_range: Tuple[int, int] = (12, 60)
    abs_delta_range: Tuple[float, float] = (0.12, 0.42)
    otm_only: bool = True
    # Entry timing cadence
    entry_mode: str = "Intraday_Breakout"  # EOD_NextOpen | Intraday_Breakout | Realtime_OTM_Direct
    direct_trigger_atr_buffer: float = 0.05  # Light +0.05 ATR directional confirmation for Realtime_OTM_Direct
    max_option_chase_ratio: float = 1.35     # Option-price anti-chase ceiling vs watchlist reference option price
    trend_ema_fast: int = 10
    trend_ema_slow: int = 30
    breakout_lookback: int = 2         # 2-day short lookback instead of 5-day extreme
    min_volume_ratio: float = 1.05     # Underlying volume confirmation ratio
    max_chase_atr: float = 1.8         # Underlying ATR anti-chase window
    # Position scaling mode
    scaling_mode: str = "S0_SingleShot"  # S0_SingleShot | S1_SplitConfirm | S2_ProfitPyramid | S3_ProfitRoll
    pyramid_profit_trigger: float = 0.40    # +40% unrealized gain required for S2 add-on
    pyramid_fraction: float = 0.50          # Add 50% of initial size on S2
    roll_profit_trigger: float = 1.00       # +100% double required for S3 roll
    roll_delta_threshold: float = 0.52      # Roll when option becomes ITM (|Delta| >= 0.52)
    roll_reinvest_ratio: float = 0.50       # Reinvest <= 50% of net profit into next OTM strike
    # Exit mode
    exit_mode: str = "E_Composite"     # E_Composite | Fixed_N
    fixed_hold_days: int = 5
    dte_exit_floor: int = 3            # Force close when <= 3 trading days to expiry
    underlying_atr_stop: float = 1.8   # Underlying structure stop distance in ATRs
    max_option_drawdown_stop: float = 0.50  # Catastrophic thesis-invalidation option loss cap (-50%)
    time_stop_days: int = 8            # Stagnation time-stop check day (8d avoids 5d pullback trough)
    time_stop_min_peak_roi: float = 0.15    # Must have achieved >= +15% peak ROI within time_stop_days
    iv_harvest_rank: float = 0.85      # Harvest Vega when IV_Rank spikes >= 85%
    iv_harvest_excess: float = 0.03    # And IV exceeds smooth smile by >= +3 vol points
    partial_tp_roi: float = 1.00       # Take 50% off at +100% ROI to lock 100% principal
    chandelier_atr_mult: float = 2.2   # Underlying ATR trailing stop on remaining runner lots


@dataclass(frozen=True)
class RiskConfig:
    """Account-level & per-position option-premium budgets (sized strictly by option_price * multiplier)."""
    initial_capital: float = 300_000.0
    risk_per_trade_pct: float = 0.030          # 3.0% equity = 9,000 RMB option premium budget per position
    single_lot_fallback_max_pct: float | None = None  # Auto-scales (~1.67x risk_per_trade_pct = 5.0%) when None
    max_underlying_risk_pct: float = 0.060     # Max 6.0% equity open option premium cost in one variety
    max_portfolio_premium_pct: float = 0.30    # Max 30% equity total open long option premium cost
    max_concurrent_positions: int = 10
    max_lots_per_order: int = 30               # Single-order lot cap on thin option orderbooks
    max_daily_loss_pct: float = 0.06           # 6% daily realized + unrealized loss circuit breaker

    def __post_init__(self) -> None:
        if self.initial_capital <= 0 or not math.isfinite(self.initial_capital):
            raise ValueError("initial_capital must be positive and finite")
        if self.single_lot_fallback_max_pct is None:
            auto_fb = round(min(0.15, self.risk_per_trade_pct * (0.020 / 0.012)), 6)
            object.__setattr__(self, "single_lot_fallback_max_pct", auto_fb)
        for attr in (
            "risk_per_trade_pct",
            "single_lot_fallback_max_pct",
            "max_underlying_risk_pct",
            "max_portfolio_premium_pct",
            "max_daily_loss_pct",
        ):
            val = getattr(self, attr)
            if not (0 < val < 1):
                raise ValueError(f"{attr} must be in (0, 1), got {val}")


@dataclass(frozen=True)
class BacktestConfig:
    """Realistic transaction cost & slippage assumptions for backtesting."""
    slippage_ticks: int = 1            # Pay +1 option tick on buy, -1 option tick on sell
    intrabar_bar_seconds: int = 900    # 15-minute bars (900s) for intraday trigger confirmation
    in_sample_end: str = "2024-06-30"  # Split point for Walk-Forward IS vs OOS evaluation


@dataclass(frozen=True)
class ExecutionConfig:
    """Fail-closed execution gateway safety settings."""
    gateway_type: str = "paper"        # paper | tqkq | ctpbee
    ctp_env: str = "simnow"            # simnow | simnow_7x24 | live
    confirm_live_trading: bool = False
    limit_slippage_ticks: int = 2      # Limit price ceiling = ask + 2 * tick (never market order)
    stale_order_timeout_sec: float = 25.0
    entry_retry_cooldown_sec: float = 60.0
    state_dir: Path = DEFAULT_STATE_DIR


@dataclass(frozen=True)
class SystemConfig:
    liquidity: LiquidityConfig = field(default_factory=LiquidityConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    lake_dir: Path = DEFAULT_LAKE_DIR

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lake_dir"] = str(self.lake_dir)
        d["execution"]["state_dir"] = str(self.execution.state_dir)
        return d
