"""Multi-dimensional Exit State Machine (E_Composite) & Fixed-Day Holding Baseline."""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from .config import StrategyConfig
from .position_scaling import OptionPosition


def evaluate_exit_decision(
    pos: OptionPosition,
    cur_opt_row: Optional[pd.Series],
    cur_fut_row: Optional[pd.Series],
    strat_cfg: StrategyConfig,
    is_data_end: bool = False,
) -> Optional[dict]:
    """Evaluate position exit rules in strict institutional priority order.

    Returns None if continuing to hold, or a dict:
        {"action": "FULL_EXIT" | "PARTIAL_EXIT", "sell_qty": int, "reason": str}
    """
    if is_data_end:
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_END_OF_SAMPLE"}

    if cur_opt_row is None:
        return None

    cur_px = float(cur_opt_row["close"]) if float(cur_opt_row["close"]) > 0 else float(cur_opt_row["settlement"])
    if cur_px <= 0:
        cur_px = pos.option_tick

    roi = pos.current_roi(cur_px)
    dte = int(cur_opt_row.get("dte", 99))

    # Update high-water marks
    if cur_px > pos.peak_opt_price:
        pos.peak_opt_price = cur_px
    if roi > pos.peak_roi:
        pos.peak_roi = roi

    fut_close = None
    atr = pos.entry_atr
    if cur_fut_row is not None:
        fut_close = float(cur_fut_row["close"]) if float(cur_fut_row["close"]) > 0 else float(cur_fut_row["settlement"])
        cur_atr = float(cur_fut_row.get("atr_14", pos.entry_atr) or pos.entry_atr)
        if cur_atr > 0:
            atr = cur_atr
        if pos.right == "C" and fut_close > pos.best_fut_price:
            pos.best_fut_price = fut_close
        elif pos.right == "P" and fut_close < pos.best_fut_price:
            pos.best_fut_price = fut_close

    # Priority 1: Mandatory DTE Safety Cutoff (prevents exponential Gamma/Theta decay & physical exercise)
    effective_dte_floor = min(strat_cfg.dte_exit_floor, max(1, strat_cfg.dte_range[0] - 2))
    if dte <= effective_dte_floor:
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_DTE_CUTOFF"}

    # Fixed holding period baseline mode (for Experiment 4 comparison)
    if strat_cfg.exit_mode == "Fixed_N":
        if pos.hold_trading_days >= strat_cfg.fixed_hold_days:
            return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": f"EXIT_FIXED_{strat_cfg.fixed_hold_days}D"}
        return None

    # --- Composite State Machine (`E_Composite`) ---

    # Priority 2A: Breakeven lock protection (after S2 pyramid add-on or single-lot +100% milestone)
    if pos.breakeven_locked and cur_px <= pos.avg_entry_price * 1.03:
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_BREAKEVEN_PROTECT"}

    # Priority 2B: Underlying Thesis Invalidation Stop (avoids tight 3% option tick whipsaws!)
    if fut_close is not None:
        if pos.right == "C" and fut_close < pos.struct_stop:
            return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_UNDERLYING_STRUCT_STOP"}
        if pos.right == "P" and fut_close > pos.struct_stop:
            return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_UNDERLYING_STRUCT_STOP"}

    if roi <= -strat_cfg.max_option_drawdown_stop:
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_MAX_PREMIUM_STOP"}

    # Priority 3: Chandelier Underlying ATR Trailing Stop on Profitable Runner
    if pos.partial_tp_done and fut_close is not None:
        if pos.right == "C":
            trail_line = pos.best_fut_price - strat_cfg.chandelier_atr_mult * atr
            if fut_close < trail_line:
                return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_CHANDELIER_TRAIL"}
        else:
            trail_line = pos.best_fut_price + strat_cfg.chandelier_atr_mult * atr
            if fut_close > trail_line:
                return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_CHANDELIER_TRAIL"}
        # For 1-lot position that couldn't split half, also guard minimum +40% option profit floor
        if pos.initial_qty == 1 and roi <= 0.40:
            return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_SINGLE_LOT_PROFIT_FLOOR"}

    # Priority 4: IV Spike / Overvaluation Harvest (capture extreme Vega expansion before vol crush)
    iv_rank = float(cur_opt_row.get("iv_rank", np.nan))
    iv_val = float(cur_opt_row.get("iv", np.nan))
    smile_val = float(cur_opt_row.get("smile_iv", np.nan))
    if (
        roi >= 0.30
        and np.isfinite(iv_rank)
        and iv_rank >= strat_cfg.iv_harvest_rank
        and np.isfinite(iv_val)
        and np.isfinite(smile_val)
        and (iv_val - smile_val) >= strat_cfg.iv_harvest_excess
    ):
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_IV_OVERHEAT_HARVEST"}

    # Priority 5: Partial Scale-Out at +100% ROI (sell half to recover 100% of initial capital!)
    if not pos.partial_tp_done and roi >= strat_cfg.partial_tp_roi:
        pos.partial_tp_done = True
        pos.breakeven_locked = True
        if pos.qty >= 2:
            half_qty = pos.qty // 2
            return {"action": "PARTIAL_EXIT", "sell_qty": half_qty, "reason": "PARTIAL_TP_LOCK_PRINCIPAL"}
        # If qty == 1, cannot sell 0.5 lot; partial_tp_done=True activates Chandelier + +40% floor!

    # Priority 6: Time Stagnation Stop (cut sideways Theta bleed if trade failed to launch in M days)
    if (
        not pos.partial_tp_done
        and pos.hold_trading_days >= strat_cfg.time_stop_days
        and pos.peak_roi < strat_cfg.time_stop_min_peak_roi
        and roi < 0.08
    ):
        return {"action": "FULL_EXIT", "sell_qty": pos.qty, "reason": "EXIT_TIME_STAGNATION"}

    return None
