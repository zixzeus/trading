"""Contract 9-grid selection, 3-tier dynamic liquidity gates, and dual-cadence entry triggers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LiquidityConfig, StrategyConfig


def filter_and_rank_watchlist(
    scored_df: pd.DataFrame,
    liq_cfg: LiquidityConfig,
    strat_cfg: StrategyConfig,
    score_col: str = "alpha_score",
) -> pd.DataFrame:
    """Filter daily cross-section by 3-tier liquidity, DTE x |Delta| bucket, and underlying trend resonance."""
    if scored_df.empty:
        return scored_df.copy()

    df = scored_df
    sc_series = df[score_col]

    # Tier 1: Series-level liquidity gate (eliminates zombie varieties/far months dynamically)
    if "series_vol" not in df.columns or "series_oi" not in df.columns:
        series_stats = (
            df.groupby(["exchange", "series_id"], as_index=False)
            .agg(series_vol=("volume", "sum"), series_oi=("open_interest", "sum"))
        )
        df = df.merge(series_stats, on=["exchange", "series_id"], how="left")
        sc_series = df[score_col]

    # Tier 2: Contract-level liquidity & anti-lottery (> 5 ticks) gate
    liq_ok = (
        (df["series_vol"] >= liq_cfg.min_series_volume)
        & (df["series_oi"] >= liq_cfg.min_series_oi)
        & (df["volume"] >= liq_cfg.min_contract_volume)
        & (df["open_interest"] >= liq_cfg.min_contract_oi)
        & (df["mkt_price"] > liq_cfg.min_tick_multiple * df["option_tick"])
        & df["fut_ref_price"].gt(0)
        & df["atr_14"].gt(0)
    )

    # Tier 3: Live bid-ask microstructure gate when live quotes are present
    if "bid" in df.columns and "ask" in df.columns:
        has_ba = df["bid"].notna() & df["ask"].notna() & (df["bid"] > 0) & (df["ask"] > df["bid"])
        mid = 0.5 * (df["bid"] + df["ask"])
        rel_spr = (df["ask"] - df["bid"]) / np.maximum(mid, 1e-8)
        max_ticks = int(getattr(liq_cfg, "max_spread_ticks", 0) or 0)
        tick_spr = (df["ask"] - df["bid"]) / np.maximum(df["option_tick"], 1e-8)
        spr_ok = (rel_spr <= liq_cfg.max_relative_spread) | ((max_ticks > 0) & (tick_spr <= max_ticks + 1e-6))
        one_sided_dead_ask = df["bid"].notna() & (df["bid"] > 0) & (df["ask"].isna() | (df["ask"] <= 0))
        liq_ok = liq_ok & (~has_ba | spr_ok) & (~one_sided_dead_ask)

    # DTE x |Delta| 9-grid bucket filter
    dte_lo, dte_hi = strat_cfg.dte_range
    del_lo, del_hi = strat_cfg.abs_delta_range
    grid_ok = (
        df["dte"].between(dte_lo, dte_hi, inclusive="both")
        & df["abs_delta"].between(del_lo, del_hi, inclusive="both")
    )
    if strat_cfg.otm_only:
        grid_ok = grid_ok & df["is_otm"]

    # Underlying directional trend alignment
    bull_trend = (df["fut_ref_price"] > df["ema_slow"]) & ((df["ema_fast"] >= df["ema_slow"]) | (df["mom_10"] > 0))
    bear_trend = (df["fut_ref_price"] < df["ema_slow"]) & ((df["ema_fast"] <= df["ema_slow"]) | (df["mom_10"] < 0))
    dir_ok = ((df["right"] == "C") & bull_trend) | ((df["right"] == "P") & bear_trend)

    # Valuation score threshold
    val_ok = sc_series >= (0.05 if strat_cfg.valuation_model == "M0_Legacy" else strat_cfg.min_composite_score)

    # For EOD_NextOpen mode, require daily breakout + volume ratio already confirmed on day T close
    if strat_cfg.entry_mode == "EOD_NextOpen":
        call_brk = (df["right"] == "C") & (df["fut_ref_price"] > df["prev_high_n"]) & (
            (df["fut_ref_price"] - df["prev_high_n"]) <= strat_cfg.max_chase_atr * df["atr_14"]
        )
        put_brk = (df["right"] == "P") & (df["fut_ref_price"] < df["prev_low_n"]) & (
            (df["prev_low_n"] - df["fut_ref_price"]) <= strat_cfg.max_chase_atr * df["atr_14"]
        )
        brk_ok = (call_brk | put_brk) & (df["fut_vol_ratio"] >= strat_cfg.min_volume_ratio)
        cand = df.loc[liq_ok & grid_ok & dir_ok & val_ok & brk_ok].copy()
    elif strat_cfg.entry_mode == "Realtime_OTM_Direct":
        # Direct OTM option mode: enter cheap undervalued OTM options aligned with trend/momentum without waiting for 6-day futures extremes
        bull_direct = (df["fut_ref_price"] > df["ema_slow"]) | ((df["fut_ref_price"] >= df["ema_fast"]) & (df["mom_10"] > -0.015))
        bear_direct = (df["fut_ref_price"] < df["ema_slow"]) | ((df["fut_ref_price"] <= df["ema_fast"]) & (df["mom_10"] < 0.015))
        dir_direct = ((df["right"] == "C") & bull_direct) | ((df["right"] == "P") & bear_direct)
        val_direct = sc_series >= strat_cfg.min_composite_score
        if "score_M0_Legacy" in df.columns:
            val_direct = val_direct | ((df["score_M0_Legacy"] > 0.04) & (sc_series > 0.0))
        cand = df.loc[liq_ok & grid_ok & dir_direct & val_direct].copy()
    else:
        # Intraday_Breakout watchlist: EOD selects undervalued trend-aligned candidates & sets breakout trigger
        near_brk_call = (df["right"] == "C") & (df["fut_ref_price"] >= df["prev_high_n"] - 0.8 * df["atr_14"])
        near_brk_put = (df["right"] == "P") & (df["fut_ref_price"] <= df["prev_low_n"] + 0.8 * df["atr_14"])
        cand = df.loc[liq_ok & grid_ok & dir_ok & val_ok & (near_brk_call | near_brk_put)].copy()

    if cand.empty:
        return cand

    if score_col != "alpha_score":
        cand["alpha_score"] = cand[score_col]

    f_hi_col = "fut_high" if "fut_high" in cand.columns else "high"
    f_lo_col = "fut_low" if "fut_low" in cand.columns else "low"
    if strat_cfg.entry_mode == "Realtime_OTM_Direct":
        buf = float(getattr(strat_cfg, "direct_trigger_atr_buffer", 0.05))
        cand["breakout_trigger"] = np.where(
            cand["right"] == "C",
            cand["fut_ref_price"] + buf * cand["atr_14"],
            cand["fut_ref_price"] - buf * cand["atr_14"],
        )
        # Prioritize liquid chains with active two-sided quotes & high OTM payoff ratio
        rank_bonus = np.zeros(len(cand), dtype=float)
        if "bid" in cand.columns and "ask" in cand.columns:
            live_ba = cand["bid"].notna() & cand["ask"].notna() & (cand["bid"] > 0) & (cand["ask"] > cand["bid"])
            rank_bonus += np.where(live_ba, 0.10, 0.0)
        if "series_vol" in cand.columns:
            rank_bonus += np.clip(np.log10(np.maximum(cand["series_vol"].to_numpy(dtype=float), 100.0)) - 2.5, 0.0, 2.0) * 0.05
        if "score_M0_Legacy" in cand.columns:
            rank_bonus += np.where(cand["score_M0_Legacy"] > 0, np.clip(cand["score_M0_Legacy"], 0.0, 0.4) * 0.25, 0.0)
        cand["_rank_score"] = cand["alpha_score"] + rank_bonus
    else:
        cand["breakout_trigger"] = np.where(
            cand["right"] == "C",
            np.maximum(cand["prev_high_n"], cand[f_hi_col]),
            np.minimum(cand["prev_low_n"], cand[f_lo_col]),
        )
        cand["_rank_score"] = cand["alpha_score"]
    cand["struct_stop_ref"] = np.where(
        cand["right"] == "C",
        cand["fut_ref_price"] - strat_cfg.underlying_atr_stop * cand["atr_14"],
        cand["fut_ref_price"] + strat_cfg.underlying_atr_stop * cand["atr_14"],
    )

    cand = cand.sort_values("_rank_score", ascending=False).drop(columns=["_rank_score"])
    if strat_cfg.one_per_underlying:
        cand = cand.drop_duplicates(["exchange", "product"], keep="first")
    return cand.head(strat_cfg.top_k_per_day * 2).reset_index(drop=True)


def confirm_intraday_breakout_15m(
    watch_row: pd.Series | dict,
    fut_15m_day: pd.DataFrame | tuple,
    opt_15m_day: pd.DataFrame | dict,
    strat_cfg: StrategyConfig,
) -> dict | None:
    """Evaluate 15-minute intraday bars on day T+1 to confirm momentum + volume resonance before entry.

    Strictly causal: requires closed 15m bar `i` breaking trigger with volume expansion,
    then executes at bar `i+1` open!
    """
    if isinstance(fut_15m_day, tuple):
        bar_dts, opens, highs, lows, closes, vols = fut_15m_day
    else:
        if fut_15m_day.empty or len(fut_15m_day) < 3:
            return None
        f_bars = fut_15m_day.sort_values("bar_dt")
        bar_dts = f_bars["bar_dt"].astype(str).to_numpy()
        opens = f_bars["open"].to_numpy(dtype=float)
        highs = f_bars["high"].to_numpy(dtype=float)
        lows = f_bars["low"].to_numpy(dtype=float)
        closes = f_bars["close"].to_numpy(dtype=float)
        vols = f_bars["volume"].to_numpy(dtype=float)

    n = len(closes)
    if n < 3:
        return None

    right = str(watch_row["right"])
    atr = float(watch_row["atr_14"])
    orb_high = float(max(highs[0], highs[1]))
    orb_low = float(min(lows[0], lows[1]))
    base_trig = float(watch_row["breakout_trigger"])
    trigger = max(base_trig, orb_high) if right == "C" else min(base_trig, orb_low)
    mean_vol = max(0.5 * float(vols[0] + vols[1]), 1.0)
    cum_vol = np.cumsum(vols)
    max_chase = strat_cfg.max_chase_atr * atr
    min_vr = strat_cfg.min_volume_ratio

    if isinstance(opt_15m_day, dict):
        opt_by_dt = opt_15m_day
    else:
        opt_by_dt = {}
        if not opt_15m_day.empty:
            for dt_s, op_v, cl_v, vl_v in zip(
                opt_15m_day["bar_dt"].astype(str),
                opt_15m_day["open"].to_numpy(dtype=float),
                opt_15m_day["close"].to_numpy(dtype=float),
                opt_15m_day["volume"].to_numpy(dtype=int),
            ):
                opt_by_dt[dt_s] = (op_v if op_v > 0 else cl_v, int(vl_v))

    for i in range(2, n - 1):
        f_close = float(closes[i])
        if right == "C":
            if not (trigger < f_close <= trigger + max_chase):
                continue
        else:
            if not (trigger - max_chase <= f_close < trigger):
                continue

        rolling_v = max(float(cum_vol[i - 1]) / i, mean_vol)
        rel_vol = float(vols[i]) / rolling_v
        if rel_vol >= min_vr:
            fill_dt = str(bar_dts[i + 1])
            fut_fill = float(opens[i + 1])
            opt_fill = None
            opt_bar_vol = 0
            if fill_dt in opt_by_dt:
                opt_fill, opt_bar_vol = opt_by_dt[fill_dt]
            return {
                "bar_dt": fill_dt,
                "fut_fill_price": fut_fill,
                "opt_15m_price": opt_fill,
                "opt_15m_vol": opt_bar_vol,
                "trigger_level": trigger,
                "rel_vol": rel_vol,
            }
    return None


def confirm_intraday_breakout_daily_ohlc(
    watch_row: pd.Series,
    next_fut_row: pd.Series,
    next_opt_row: pd.Series,
    strat_cfg: StrategyConfig,
) -> dict | None:
    """Causal intraday stop-breakout approximation when only daily OHLCV bars exist (e.g. CZCE 2024 706k table).

    Verifies that on day T+1:
    1. Underlying did NOT gap past max_chase_atr at open (avoids buying unfillable limit-up/gap spikes);
    2. Intraday range crossed `breakout_trigger` accompanied by daily volume confirmation (`fut_vol_ratio >= min_volume_ratio`);
    3. Estimates option entry price cleanly at `trigger` via Delta-Gamma Taylor expansion from day T+1 open!
    """
    right = str(watch_row["right"])
    atr = float(watch_row["atr_14"])
    trigger = float(watch_row["breakout_trigger"])

    f_open = float(next_fut_row["open"]) if float(next_fut_row["open"]) > 0 else float(next_fut_row["close"])
    f_high = float(next_fut_row["high"]) if float(next_fut_row["high"]) > 0 else f_open
    f_low = float(next_fut_row["low"]) if float(next_fut_row["low"]) > 0 else f_open
    f_vol_ratio = float(next_fut_row.get("fut_vol_ratio", 1.0) or 1.0)

    opt_open = float(next_opt_row["open"]) if float(next_opt_row["open"]) > 0 else float(watch_row["mkt_price"])
    opt_high = float(next_opt_row["high"]) if float(next_opt_row["high"]) > 0 else float(next_opt_row["close"])
    if opt_open <= 0:
        return None

    if right == "C":
        if f_open > trigger + strat_cfg.max_chase_atr * atr:
            return None  # Excess gap chase rejected
        if f_high <= trigger or f_vol_ratio < strat_cfg.min_volume_ratio:
            return None
        fut_exec = max(f_open, trigger)
    else:
        if f_open < trigger - strat_cfg.max_chase_atr * atr:
            return None
        if f_low >= trigger or f_vol_ratio < strat_cfg.min_volume_ratio:
            return None
        fut_exec = min(f_open, trigger)

    df_move = fut_exec - f_open
    est_opt = opt_open + float(watch_row["delta"]) * df_move + 0.5 * float(watch_row["gamma"]) * (df_move ** 2)
    # Clamp realistically within day T+1 traded [open, high] range
    est_opt = max(opt_open, min(est_opt, max(opt_open, opt_high)))
    return {
        "bar_dt": str(next_fut_row["trade_date"]) + " Intraday",
        "fut_fill_price": fut_exec,
        "opt_15m_price": est_opt,
        "opt_15m_vol": int(next_opt_row["volume"]),
        "trigger_level": trigger,
        "rel_vol": f_vol_ratio,
    }
