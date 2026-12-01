"""Full-market Commodity Options Quantitative Trading System.

Architecture:
- config: Immutable configuration for capital, risk, liquidity, and experiment grids
- symbol_mapper: Bi-directional symbol parser & translator across TqSdk, CZCE raw, and CTP/ctpbee
- data_lake: Parquet data lake builder & loader across all 5 Chinese commodity exchanges
- pricing_surface: American-76 / Black-76 pricing, Greeks, Volatility Cone, and 4 valuation models
- signals_entry: DTE x |Delta| 9-grid selector + EOD & Intraday (15m/30m) breakout resonance triggers
- position_scaling: Integer-lot full-premium sizing + 4 scaling/pyramiding/roll modes (S0..S3)
- exit_manager: Fixed-day baseline exits & 5-priority composite exit state machine (E_Composite)
- backtest_lab: Zero-lookahead event-driven portfolio backtester + 5 experimental suites + TqBacktest verifier
- execution_gateway: Fail-closed risk firewall + Paper / TqKq / ctpbee (SimNow & Live) limit-order gateways
- dashboard_generator: Self-contained interactive HTML dashboards for experiments & daily watchlist
"""

from .config import (
    COMMODITY_SPECS,
    BacktestConfig,
    ExecutionConfig,
    LiquidityConfig,
    RiskConfig,
    StrategyConfig,
    SystemConfig,
)
from .symbol_mapper import ParsedOption, parse_option_symbol, to_ctpbee_symbol, to_tq_symbol

__all__ = [
    "COMMODITY_SPECS",
    "BacktestConfig",
    "ExecutionConfig",
    "LiquidityConfig",
    "RiskConfig",
    "StrategyConfig",
    "SystemConfig",
    "ParsedOption",
    "parse_option_symbol",
    "to_ctpbee_symbol",
    "to_tq_symbol",
]
