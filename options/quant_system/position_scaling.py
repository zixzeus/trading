"""Position state representation, full-premium integer-lot sizing, and 4 scaling/roll modes (S0..S3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .config import LiquidityConfig, RiskConfig, StrategyConfig


@dataclass
class OptionPosition:
    position_id: int
    exchange: str
    product: str
    underlying_contract: str
    series_id: str
    contract: str
    tq_symbol: str
    right: str
    strike: float
    expiry_date: str
    multiplier: float
    option_tick: float
    fee_per_lot: float

    entry_date: str
    entry_bar_dt: str
    qty: int
    initial_qty: int
    reserved_qty: int          # Used by S1_SplitConfirm for 2nd tranche
    avg_entry_price: float
    total_cost_rmb: float      # Active open premium cost basis (qty * avg_entry_price * mult)
    cum_fees_rmb: float

    entry_fut_price: float
    best_fut_price: float
    entry_atr: float
    struct_stop: float

    entry_iv: float
    entry_alpha_score: float
    peak_opt_price: float
    peak_roi: float = 0.0
    hold_trading_days: int = 0
    scale_count: int = 0
    roll_count: int = 0
    partial_tp_done: bool = False
    breakeven_locked: bool = False
    realized_pnl_rmb: float = 0.0
    legs_history: list[dict] = field(default_factory=list)

    def current_market_value(self, opt_price: float) -> float:
        return max(0.0, float(opt_price)) * self.multiplier * self.qty

    def current_roi(self, opt_price: float) -> float:
        if self.avg_entry_price <= 0:
            return 0.0
        return float(opt_price) / self.avg_entry_price - 1.0


def compute_initial_order_lots(
    equity: float,
    cash: float,
    entry_fill_price: float,
    multiplier: float,
    fee_per_lot: float,
    avail_volume: int,
    open_underlying_cost: float,
    open_portfolio_cost: float,
    risk_cfg: RiskConfig,
    liq_cfg: LiquidityConfig,
    strat_cfg: StrategyConfig,
) -> tuple[int, int]:
    """Return `(initial_lots, reserved_second_tranche_lots)` sized strictly by per-lot option premium consumption.

    Capital consumed per option lot = `entry_fill_price * multiplier + 2 * fee_per_lot` (never futures notional/margin).
    """
    if entry_fill_price <= 0 or multiplier <= 0 or equity <= 0:
        return 0, 0

    unit_cost = entry_fill_price * multiplier + 2.0 * fee_per_lot
    trade_budget = equity * risk_cfg.risk_per_trade_pct
    und_room = max(0.0, equity * risk_cfg.max_underlying_risk_pct - open_underlying_cost)
    port_room = max(0.0, equity * risk_cfg.max_portfolio_premium_pct - open_portfolio_cost)
    eff_budget = min(trade_budget, und_room, port_room, cash * 0.98)

    target_qty = int(eff_budget // unit_cost)
    # Graceful 1-lot fallback for higher-multiplier varieties if within single_lot_fallback_max_pct
    fb_pct = float(risk_cfg.single_lot_fallback_max_pct or risk_cfg.risk_per_trade_pct)
    if target_qty == 0:
        fallback_cap = min(equity * fb_pct, und_room, port_room, cash * 0.98)
        if unit_cost <= fallback_cap:
            target_qty = 1

    if target_qty <= 0:
        return 0, 0

    liq_cap = max(1, int(max(avail_volume, 1) * liq_cfg.max_volume_participation))
    max_order_cap = max(1, int(getattr(risk_cfg, "max_lots_per_order", 30) or 30))
    target_qty = min(target_qty, liq_cap, max_order_cap)

    if strat_cfg.scaling_mode == "S1_SplitConfirm" and target_qty >= 2:
        init_qty = max(1, target_qty // 2)
        return init_qty, target_qty - init_qty
    return target_qty, 0


def evaluate_scaling_or_roll(
    pos: OptionPosition,
    cur_opt_row: pd.Series,
    cur_fut_row: pd.Series,
    day_chain_df: Optional[pd.DataFrame],
    equity: float,
    cash: float,
    open_underlying_cost: float,
    open_portfolio_cost: float,
    risk_cfg: RiskConfig,
    liq_cfg: LiquidityConfig,
    strat_cfg: StrategyConfig,
    slippage_ticks: int = 1,
    prev_best_fut: Optional[float] = None,
) -> Optional[dict]:
    """Evaluate S0..S3 scaling or profit-roll rules on an active profitable position.

    Never averages down on a losing option position!
    """
    mode = strat_cfg.scaling_mode
    if mode == "S0_SingleShot":
        return None

    cur_px = float(cur_opt_row["close"]) if float(cur_opt_row["close"]) > 0 else float(cur_opt_row["settlement"])
    if cur_px <= 0:
        return None
    roi = pos.current_roi(cur_px)
    dte = int(cur_opt_row.get("dte", 0))
    if dte <= strat_cfg.dte_exit_floor + 4:
        return None

    ref_best = pos.best_fut_price if prev_best_fut is None else prev_best_fut
    fut_close = float(cur_fut_row["close"]) if float(cur_fut_row["close"]) > 0 else float(cur_fut_row["settlement"])
    is_new_trend_ext = (fut_close > ref_best) if pos.right == "C" else (fut_close < ref_best)

    # S1: 50% + 50% Confirmation Tranche
    if mode == "S1_SplitConfirm":
        if pos.scale_count == 0 and pos.reserved_qty > 0 and roi >= 0.05 and is_new_trend_ext:
            buy_px = cur_px + slippage_ticks * pos.option_tick
            unit_cost = buy_px * pos.multiplier + pos.fee_per_lot
            und_room = max(0.0, equity * risk_cfg.max_underlying_risk_pct - open_underlying_cost)
            port_room = max(0.0, equity * risk_cfg.max_portfolio_premium_pct - open_portfolio_cost)
            max_add = int(min(und_room, port_room, cash * 0.98) // unit_cost)
            add_qty = min(pos.reserved_qty, max_add)
            if add_qty >= 1:
                return {"action": "ADD_SAME", "add_qty": add_qty, "exec_price": buy_px, "reason": "S1_ConfirmTranche"}
        return None

    # S2: Profit-Cushioned Pyramid (+40% unrealized gain + new underlying structure extension)
    if mode == "S2_ProfitPyramid":
        if pos.scale_count == 0 and roi >= strat_cfg.pyramid_profit_trigger and is_new_trend_ext:
            buy_px = cur_px + slippage_ticks * pos.option_tick
            desired_add = max(1, int(round(pos.initial_qty * strat_cfg.pyramid_fraction)))
            unit_cost = buy_px * pos.multiplier + pos.fee_per_lot
            # Cap add-on cost so unrealized profit cushion covers >= 60% of the added exposure
            unrealized_gain = (cur_px - pos.avg_entry_price) * pos.multiplier * pos.qty
            und_room = max(0.0, equity * risk_cfg.max_underlying_risk_pct - open_underlying_cost)
            port_room = max(0.0, equity * risk_cfg.max_portfolio_premium_pct - open_portfolio_cost)
            max_add = int(min(und_room, port_room, cash * 0.98, unrealized_gain * 1.6) // unit_cost)
            add_qty = min(desired_add, max_add)
            if add_qty >= 1:
                return {
                    "action": "ADD_SAME",
                    "add_qty": add_qty,
                    "exec_price": buy_px,
                    "lock_breakeven": True,
                    "reason": "S2_ProfitPyramid",
                }
        return None

    # S3: Principal Recovery + OTM Strike Roll-Up / Roll-Down
    if mode == "S3_ProfitRoll":
        cur_abs_delta = abs(float(cur_opt_row.get("delta", 0.0) or 0.0))
        if (
            pos.roll_count == 0
            and roi >= strat_cfg.roll_profit_trigger
            and cur_abs_delta >= strat_cfg.roll_delta_threshold
            and day_chain_df is not None
            and not day_chain_df.empty
        ):
            # Look for next OTM strike on same series & right with |Delta| in [0.20, 0.35]
            cands = day_chain_df.loc[
                (day_chain_df["exchange"] == pos.exchange)
                & (day_chain_df["series_id"] == pos.series_id)
                & (day_chain_df["right"] == pos.right)
                & (day_chain_df["is_otm"])
                & (day_chain_df["abs_delta"].between(0.18, 0.36))
                & (day_chain_df["volume"] >= liq_cfg.min_contract_volume)
                & (day_chain_df["mkt_price"] > liq_cfg.min_tick_multiple * day_chain_df["option_tick"])
            ].sort_values("alpha_score", ascending=False)

            if not cands.empty:
                target = cands.iloc[0]
                sell_px = max(pos.option_tick, cur_px - slippage_ticks * pos.option_tick)
                net_profit = (sell_px - pos.avg_entry_price) * pos.multiplier * pos.qty - 2.0 * pos.fee_per_lot * pos.qty
                reinvest_budget = min(net_profit * strat_cfg.roll_reinvest_ratio, equity * risk_cfg.risk_per_trade_pct)
                new_buy_px = float(target["mkt_price"]) + slippage_ticks * float(target["option_tick"])
                new_unit = new_buy_px * float(target["multiplier"]) + float(target["fee_per_lot"])
                new_qty = int(reinvest_budget // new_unit)
                if new_qty >= 1:
                    return {
                        "action": "ROLL_OTM",
                        "sell_price": sell_px,
                        "new_target_row": target,
                        "new_qty": new_qty,
                        "new_buy_price": new_buy_px,
                        "reason": "S3_RollToOTM_ZeroPrincipalRisk",
                    }
    return None
