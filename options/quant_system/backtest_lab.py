"""Zero-lookahead Event-Driven Option Portfolio Backtester & 5-Suite Experimental Lab."""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Optional
import numpy as np
import pandas as pd

from .config import COMMODITY_SPECS, SystemConfig, get_variety_spec
from .exit_manager import evaluate_exit_decision
from .fundamental_factors import attach_causal_fundamental_features, compute_fundamental_resonance_scores
from .position_scaling import OptionPosition, compute_initial_order_lots, evaluate_scaling_or_roll
from .pricing_surface import compute_underlying_features, score_daily_cross_section
from .signals_entry import (
    confirm_intraday_breakout_15m,
    confirm_intraday_breakout_daily_ohlc,
    filter_and_rank_watchlist,
)


def precompute_enriched_panel(
    futures_1d: pd.DataFrame,
    options_1d: pd.DataFrame,
    base_cfg: SystemConfig,
    cache_prefix: Optional[str] = None,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precompute causal underlying Volatility Cone/trend/fundamental features & all valuation models (M0..M4).

    Persists enriched panels to `base_cfg.lake_dir` when `cache_prefix` is supplied, and fast-upgrades
    legacy caches missing `score_M4_TripleResonance` without re-solving CRR IV trees.
    """
    if cache_prefix and not force_recompute:
        f_pq = base_cfg.lake_dir / f"{cache_prefix}_fut_enriched.parquet"
        o_pq = base_cfg.lake_dir / f"{cache_prefix}_opt_enriched.parquet"
        if f_pq.exists() and o_pq.exists():
            f_cached = pd.read_parquet(f_pq)
            o_cached = pd.read_parquet(o_pq)
            if "score_M4_TripleResonance" not in o_cached.columns or "inv_chg_20d" not in f_cached.columns:
                drop_fund_cols = ["carry_ann", "prod_oi", "oi_chg_5d", "inv_level", "inv_chg_20d", "inv_zscore_60d", "inv_reliable"]
                f_base = f_cached.drop(columns=[c for c in drop_fund_cols if c in f_cached.columns])
                f_cached = attach_causal_fundamental_features(f_base, lake_dir=base_cfg.lake_dir, use_akshare_network=True)
                o_base = o_cached.drop(columns=[c for c in drop_fund_cols if c in o_cached.columns])
                f_fund_slice = f_cached[["trade_date", "exchange", "underlying_contract", "inv_level", "inv_chg_20d", "inv_zscore_60d", "inv_reliable", "carry_ann", "oi_chg_5d"]]
                o_cached = o_base.merge(f_fund_slice, on=["trade_date", "exchange", "underlying_contract"], how="left")
                o_cached = compute_fundamental_resonance_scores(o_cached, base_cfg.strategy)
                f_cached.to_parquet(f_pq, index=False)
                o_cached.to_parquet(o_pq, index=False)
            else:
                # Re-evaluate lightweight M4 weights if StrategyConfig.fundamental_weight changed
                o_cached = compute_fundamental_resonance_scores(o_cached, base_cfg.strategy)
            return f_cached, o_cached

    fut_feat = compute_underlying_features(futures_1d, base_cfg.strategy)
    fut_feat = attach_causal_fundamental_features(
        fut_feat,
        lake_dir=base_cfg.lake_dir,
        use_akshare_network=bool(cache_prefix),
    )

    fut_merge_cols = [
        "trade_date", "exchange", "underlying_contract",
        "fut_ref_price", "open", "high", "low", "atr_14",
        "ema_fast", "ema_slow", "prev_high_n", "prev_low_n",
        "fut_vol_ratio", "mom_20" if "mom_20" in fut_feat.columns else "mom_10", "rv_20",
        "rv_cone_p25", "rv_cone_p50", "rv_cone_p75", "rv_cone_min", "rv_cone_max",
        "inv_level", "inv_chg_20d", "inv_zscore_60d", "inv_reliable", "carry_ann", "oi_chg_5d",
    ]
    fut_renamed = fut_feat[fut_merge_cols].rename(
        columns={"open": "fut_open", "high": "fut_high", "low": "fut_low"}
    )

    s_tot = (
        options_1d.groupby(["trade_date", "exchange", "series_id"], as_index=False)
        .agg(series_vol=("volume", "sum"), series_oi=("open_interest", "sum"))
    )
    opt_with_tot = options_1d.merge(s_tot, on=["trade_date", "exchange", "series_id"], how="left")
    opt_tradable = opt_with_tot.loc[(opt_with_tot["volume"] > 0) | (opt_with_tot["open_interest"] >= 10)].copy()

    merged = opt_tradable.merge(
        fut_renamed,
        on=["trade_date", "exchange", "underlying_contract"],
        how="inner",
    )

    scored_days = []
    for _, day_slice in merged.groupby("trade_date", sort=True):
        scored = score_daily_cross_section(day_slice, base_cfg.strategy, refine_american_top=False)
        scored_days.append(scored)

    enriched_opt = pd.concat(scored_days, ignore_index=True) if scored_days else pd.DataFrame()
    if cache_prefix and not enriched_opt.empty:
        base_cfg.lake_dir.mkdir(parents=True, exist_ok=True)
        fut_feat.to_parquet(base_cfg.lake_dir / f"{cache_prefix}_fut_enriched.parquet", index=False)
        enriched_opt.to_parquet(base_cfg.lake_dir / f"{cache_prefix}_opt_enriched.parquet", index=False)
    return fut_feat, enriched_opt


def _build_fast_index_cache(
    fut_feat: pd.DataFrame,
    enriched_opt: pd.DataFrame,
    futures_15m: Optional[pd.DataFrame] = None,
    options_15m: Optional[pd.DataFrame] = None,
) -> dict:
    """Build O(1) dict caches once using C-fast `to_dict('records')` (100x faster than `iterrows()`)."""
    opt_df_by_date: dict[str, pd.DataFrame] = {
        str(d): g for d, g in enriched_opt.groupby("trade_date", sort=False)
    }
    opt_map_by_date: dict[str, dict[str, dict]] = {}
    for d, g in opt_df_by_date.items():
        recs = g.to_dict("records")
        opt_map_by_date[d] = {str(r["tq_symbol"]): r for r in recs}

    fut_by_date_und: dict[tuple[str, str, str], dict] = {
        (str(r["trade_date"]), str(r["exchange"]), str(r["underlying_contract"])): r
        for r in fut_feat.to_dict("records")
    }

    fut15_idx: dict[tuple[str, str, str], tuple] = {}
    if futures_15m is not None and not futures_15m.empty:
        f15_s = futures_15m.sort_values("bar_dt")
        for (d, ex, uc), g in f15_s.groupby(["trade_date", "exchange", "underlying_contract"], sort=False):
            if len(g) >= 3:
                fut15_idx[(str(d), str(ex), str(uc))] = (
                    g["bar_dt"].astype(str).to_numpy(),
                    g["open"].to_numpy(dtype=float),
                    g["high"].to_numpy(dtype=float),
                    g["low"].to_numpy(dtype=float),
                    g["close"].to_numpy(dtype=float),
                    g["volume"].to_numpy(dtype=float),
                )

    opt15_idx: dict[tuple[str, str], dict[str, tuple[float, int]]] = {}
    if options_15m is not None and not options_15m.empty:
        for d, sym, bdt, op_v, cl_v, vl_v in zip(
            options_15m["trade_date"].astype(str),
            options_15m["tq_symbol"].astype(str),
            options_15m["bar_dt"].astype(str),
            options_15m["open"].to_numpy(dtype=float),
            options_15m["close"].to_numpy(dtype=float),
            options_15m["volume"].to_numpy(dtype=int),
        ):
            opt15_idx.setdefault((d, sym), {})[bdt] = (op_v if op_v > 0 else cl_v, int(vl_v))

    return {
        "all_dates": sorted(opt_df_by_date.keys()),
        "opt_df_by_date": opt_df_by_date,
        "opt_map_by_date": opt_map_by_date,
        "fut_by_date_und": fut_by_date_und,
        "fut15_idx": fut15_idx,
        "opt15_idx": opt15_idx,
    }


def run_portfolio_backtest(
    fut_feat: pd.DataFrame,
    enriched_opt: pd.DataFrame,
    cfg: SystemConfig,
    futures_15m: Optional[pd.DataFrame] = None,
    options_15m: Optional[pd.DataFrame] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    experiment_tag: str = "default",
    _index_cache: Optional[dict] = None,
) -> dict:
    """Execute zero-lookahead event-driven long-option portfolio backtest."""
    score_col = f"score_{cfg.strategy.valuation_model}"
    if not enriched_opt.empty and score_col not in enriched_opt.columns:
        raise ValueError(f"Missing precomputed score column {score_col}")

    cache = _index_cache or _build_fast_index_cache(fut_feat, enriched_opt, futures_15m, options_15m)
    trading_dates = [
        d for d in cache["all_dates"]
        if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
    ]
    if not trading_dates:
        return _empty_result(cfg, experiment_tag)

    opt_df_by_date = cache["opt_df_by_date"]
    opt_map_by_date = cache["opt_map_by_date"]
    fut_by_date_und = cache["fut_by_date_und"]
    fut15_idx = cache["fut15_idx"]
    opt15_idx = cache["opt15_idx"]

    cash = float(cfg.risk.initial_capital)
    prev_equity = cash
    open_positions: list[OptionPosition] = []
    pending_watchlist = pd.DataFrame()
    closed_trades: list[dict] = []
    equity_curve: list[dict] = []
    pos_seq = 0
    slip_ticks = cfg.backtest.slippage_ticks

    for d_idx, t_date in enumerate(trading_dates):
        is_last_day = d_idx == (len(trading_dates) - 1)
        day_opt_raw = opt_df_by_date[t_date]
        day_opt_df: Optional[pd.DataFrame] = None
        day_opt_map = opt_map_by_date[t_date]

        # ------------------------------------------------------------------
        # STEP 1: Execute entries on Day T from Day T-1's EOD Watchlist (ZERO look-ahead!)
        # ------------------------------------------------------------------
        if not pending_watchlist.empty and not is_last_day and len(open_positions) < cfg.risk.max_concurrent_positions:
            opened_today = 0
            held_underlyings = {(p.exchange, p.product) for p in open_positions}
            for w_row in pending_watchlist.to_dict("records"):
                if opened_today >= cfg.strategy.top_k_per_day or len(open_positions) >= cfg.risk.max_concurrent_positions:
                    break
                ex_prod = (str(w_row["exchange"]), str(w_row["product"]))
                if cfg.strategy.one_per_underlying and ex_prod in held_underlyings:
                    continue

                tq_sym = str(w_row["tq_symbol"])
                cur_orow = day_opt_map.get(tq_sym)
                cur_frow = fut_by_date_und.get((t_date, str(w_row["exchange"]), str(w_row["underlying_contract"])))
                if cur_orow is None or cur_frow is None:
                    continue
                if int(cur_orow["volume"]) <= 0:
                    continue

                entry_bar_dt = t_date + " 09:00:00"
                raw_opt_px = 0.0
                fut_entry_px = float(cur_frow["open"]) if float(cur_frow["open"]) > 0 else float(cur_frow["fut_ref_price"])
                avail_vol = int(cur_orow["volume"])

                if cfg.strategy.entry_mode == "EOD_NextOpen":
                    raw_opt_px = float(cur_orow["open"]) if float(cur_orow["open"]) > 0 else float(cur_orow["close"])
                else:
                    # Intraday_Breakout: use 15m bars when available, else causal OHLCV stop-breakout model
                    f15 = fut15_idx.get((t_date, str(w_row["exchange"]), str(w_row["underlying_contract"])))
                    if f15 is not None:
                        o15 = opt15_idx.get((t_date, tq_sym), {})
                        trig = confirm_intraday_breakout_15m(w_row, f15, o15, cfg.strategy)
                        if trig is None:
                            continue
                        entry_bar_dt = trig["bar_dt"]
                        fut_entry_px = trig["fut_fill_price"]
                        if trig["opt_15m_price"] and trig["opt_15m_price"] > 0:
                            raw_opt_px = trig["opt_15m_price"]
                            avail_vol = max(avail_vol, trig["opt_15m_vol"])
                        else:
                            # Delta-adjusted from daily open when 15m option bar had thin print
                            o_open = float(cur_orow["open"]) if float(cur_orow["open"]) > 0 else float(w_row["mkt_price"])
                            f_open = float(cur_frow["open"]) if float(cur_frow["open"]) > 0 else fut_entry_px
                            raw_opt_px = max(float(w_row["option_tick"]), o_open + float(w_row["delta"]) * (fut_entry_px - f_open))
                    else:
                        trig = confirm_intraday_breakout_daily_ohlc(w_row, cur_frow, cur_orow, cfg.strategy)
                        if trig is None:
                            continue
                        entry_bar_dt = trig["bar_dt"]
                        fut_entry_px = trig["fut_fill_price"]
                        raw_opt_px = float(trig["opt_15m_price"])

                if raw_opt_px <= float(w_row["option_tick"]) * cfg.liquidity.min_tick_multiple:
                    continue

                tick = float(w_row["option_tick"])
                mult = float(w_row["multiplier"])
                fee_lot = float(w_row["fee_per_lot"])
                fill_px = raw_opt_px + slip_ticks * tick

                open_und_cost = sum(p.total_cost_rmb for p in open_positions if p.product == str(w_row["product"]))
                open_port_cost = sum(p.total_cost_rmb for p in open_positions)
                cur_eq_est = cash + sum(
                    p.current_market_value(
                        float(day_opt_map[p.tq_symbol]["close"] or day_opt_map[p.tq_symbol]["settlement"])
                        if p.tq_symbol in day_opt_map else p.avg_entry_price
                    )
                    for p in open_positions
                )

                init_qty, res_qty = compute_initial_order_lots(
                    equity=cur_eq_est,
                    cash=cash,
                    entry_fill_price=fill_px,
                    multiplier=mult,
                    fee_per_lot=fee_lot,
                    avail_volume=avail_vol,
                    open_underlying_cost=open_und_cost,
                    open_portfolio_cost=open_port_cost,
                    risk_cfg=cfg.risk,
                    liq_cfg=cfg.liquidity,
                    strat_cfg=cfg.strategy,
                )
                if init_qty <= 0:
                    continue

                cost_rmb = fill_px * mult * init_qty
                entry_fee = fee_lot * init_qty
                if cash < cost_rmb + entry_fee:
                    continue

                cash -= (cost_rmb + entry_fee)
                pos_seq += 1
                atr_val = float(w_row["atr_14"])
                struct_stop = (
                    fut_entry_px - cfg.strategy.underlying_atr_stop * atr_val
                    if str(w_row["right"]) == "C"
                    else fut_entry_px + cfg.strategy.underlying_atr_stop * atr_val
                )
                new_pos = OptionPosition(
                    position_id=pos_seq,
                    exchange=str(w_row["exchange"]),
                    product=str(w_row["product"]),
                    underlying_contract=str(w_row["underlying_contract"]),
                    series_id=str(w_row["series_id"]),
                    contract=str(w_row["contract"]),
                    tq_symbol=tq_sym,
                    right=str(w_row["right"]),
                    strike=float(w_row["strike"]),
                    expiry_date=str(w_row["expiry_date"]),
                    multiplier=mult,
                    option_tick=tick,
                    fee_per_lot=fee_lot,
                    entry_date=t_date,
                    entry_bar_dt=entry_bar_dt,
                    qty=init_qty,
                    initial_qty=init_qty,
                    reserved_qty=res_qty,
                    avg_entry_price=fill_px,
                    total_cost_rmb=cost_rmb,
                    cum_fees_rmb=entry_fee,
                    entry_fut_price=fut_entry_px,
                    best_fut_price=fut_entry_px,
                    entry_atr=atr_val,
                    struct_stop=struct_stop,
                    entry_iv=float(w_row["iv"]) if np.isfinite(w_row["iv"]) else 0.0,
                    entry_alpha_score=float(w_row["alpha_score"]),
                    peak_opt_price=fill_px,
                    legs_history=[{"date": t_date, "type": "BUY_INIT", "qty": init_qty, "price": fill_px}],
                )
                open_positions.append(new_pos)
                held_underlyings.add(ex_prod)
                opened_today += 1

        # ------------------------------------------------------------------
        # STEP 2: Evaluate Exits & Scaling/Rolls on Open Positions
        # ------------------------------------------------------------------
        surviving_positions: list[OptionPosition] = []
        rolled_new_positions: list[OptionPosition] = []

        for pos in open_positions:
            if pos.entry_date < t_date:
                pos.hold_trading_days += 1

            cur_orow = day_opt_map.get(pos.tq_symbol)
            cur_frow = fut_by_date_und.get((t_date, pos.exchange, pos.underlying_contract))
            prev_best_fut = pos.best_fut_price

            # Handle missing quote near expiry or end of dataset
            days_left_cal = (pd.to_datetime(pos.expiry_date) - pd.to_datetime(t_date)).days
            force_close_missing = (cur_orow is None and days_left_cal <= cfg.strategy.dte_exit_floor) or is_last_day

            exit_dec = None
            if pos.entry_date < t_date or is_last_day or days_left_cal <= cfg.strategy.dte_exit_floor:
                exit_dec = evaluate_exit_decision(
                    pos=pos,
                    cur_opt_row=cur_orow,
                    cur_fut_row=cur_frow,
                    strat_cfg=cfg.strategy,
                    is_data_end=force_close_missing,
                )

            if exit_dec is not None:
                ref_px = pos.avg_entry_price
                if cur_orow is not None:
                    c_px = float(cur_orow["close"]) if float(cur_orow["close"]) > 0 else float(cur_orow["settlement"])
                    if c_px > 0:
                        ref_px = c_px
                elif cur_frow is not None:
                    # Intrinsic value fallback if contract stopped printing on final day
                    f_px = float(cur_frow["fut_ref_price"])
                    sign = 1.0 if pos.right == "C" else -1.0
                    ref_px = max(pos.option_tick, sign * (f_px - pos.strike))

                sell_px = max(pos.option_tick, ref_px - slip_ticks * pos.option_tick)
                sell_qty = int(exit_dec["sell_qty"])
                exit_fee = pos.fee_per_lot * sell_qty
                proceeds = sell_px * pos.multiplier * sell_qty - exit_fee
                leg_cost = pos.avg_entry_price * pos.multiplier * sell_qty
                leg_pnl = proceeds - leg_cost
                cash += proceeds
                pos.cum_fees_rmb += exit_fee

                if exit_dec["action"] == "PARTIAL_EXIT" and sell_qty < pos.qty:
                    pos.qty -= sell_qty
                    pos.total_cost_rmb = pos.avg_entry_price * pos.multiplier * pos.qty
                    pos.realized_pnl_rmb += leg_pnl
                    pos.legs_history.append({"date": t_date, "type": "SELL_HALF", "qty": sell_qty, "price": sell_px})
                    surviving_positions.append(pos)
                else:
                    # Full exit -> record completed trade
                    total_net_pnl = pos.realized_pnl_rmb + leg_pnl - (pos.cum_fees_rmb - exit_fee)
                    init_notional = pos.avg_entry_price * pos.multiplier * max(pos.initial_qty, 1)
                    spec = get_variety_spec(pos.product, pos.exchange)
                    closed_trades.append({
                        "position_id": pos.position_id,
                        "exchange": pos.exchange,
                        "product": pos.product,
                        "sector": spec.sector,
                        "contract": pos.contract,
                        "tq_symbol": pos.tq_symbol,
                        "right": pos.right,
                        "strike": pos.strike,
                        "entry_date": pos.entry_date,
                        "entry_bar_dt": pos.entry_bar_dt,
                        "exit_date": t_date,
                        "hold_days": pos.hold_trading_days,
                        "initial_qty": pos.initial_qty,
                        "final_exit_qty": sell_qty,
                        "entry_price": round(pos.avg_entry_price, 4),
                        "exit_price": round(sell_px, 4),
                        "peak_roi_pct": round(pos.peak_roi * 100.0, 2),
                        "net_pnl_rmb": round(total_net_pnl, 2),
                        "roi_pct": round((total_net_pnl / max(init_notional, 1.0)) * 100.0, 2),
                        "scale_count": pos.scale_count,
                        "roll_count": pos.roll_count,
                        "partial_tp": pos.partial_tp_done,
                        "exit_reason": exit_dec["reason"],
                        "entry_iv": round(pos.entry_iv, 4),
                        "alpha_score": round(pos.entry_alpha_score, 4),
                    })
                continue

            # Position continues -> check S1 / S2 / S3 Scaling or Roll (only on days strictly after entry_date)
            if pos.entry_date < t_date and cfg.strategy.scaling_mode != "S0_SingleShot" and cur_orow is not None and cur_frow is not None:
                if cfg.strategy.scaling_mode == "S3_ProfitRoll" and day_opt_df is None:
                    day_opt_df = day_opt_raw.assign(alpha_score=day_opt_raw[score_col])
                open_und_cost = sum(p.total_cost_rmb for p in open_positions if p.product == pos.product)
                open_port_cost = sum(p.total_cost_rmb for p in open_positions)
                scale_act = evaluate_scaling_or_roll(
                    pos=pos,
                    cur_opt_row=cur_orow,
                    cur_fut_row=cur_frow,
                    day_chain_df=day_opt_df,
                    equity=prev_equity,
                    cash=cash,
                    open_underlying_cost=open_und_cost,
                    open_portfolio_cost=open_port_cost,
                    risk_cfg=cfg.risk,
                    liq_cfg=cfg.liquidity,
                    strat_cfg=cfg.strategy,
                    slippage_ticks=slippage_ticks if False else slip_ticks,
                    prev_best_fut=prev_best_fut,
                )
                if scale_act is not None:
                    if scale_act["action"] == "ADD_SAME":
                        add_q = int(scale_act["add_qty"])
                        add_px = float(scale_act["exec_price"])
                        add_cost = add_px * pos.multiplier * add_q
                        add_fee = pos.fee_per_lot * add_q
                        if cash >= add_cost + add_fee:
                            cash -= (add_cost + add_fee)
                            new_tot_qty = pos.qty + add_q
                            pos.avg_entry_price = (pos.avg_entry_price * pos.qty + add_px * add_q) / new_tot_qty
                            pos.qty = new_tot_qty
                            pos.total_cost_rmb = pos.avg_entry_price * pos.multiplier * pos.qty
                            pos.cum_fees_rmb += add_fee
                            pos.scale_count += 1
                            pos.reserved_qty = max(0, pos.reserved_qty - add_q)
                            if scale_act.get("lock_breakeven"):
                                pos.breakeven_locked = True
                            pos.legs_history.append({"date": t_date, "type": scale_act["reason"], "qty": add_q, "price": add_px})
                    elif scale_act["action"] == "ROLL_OTM":
                        # Close ITM winner completely and open next OTM strike using <=50% of profit!
                        sell_px = float(scale_act["sell_price"])
                        exit_fee = pos.fee_per_lot * pos.qty
                        proceeds = sell_px * pos.multiplier * pos.qty - exit_fee
                        leg_cost = pos.avg_entry_price * pos.multiplier * pos.qty
                        leg_pnl = proceeds - leg_cost
                        cash += proceeds
                        pos.cum_fees_rmb += exit_fee
                        total_net_pnl = pos.realized_pnl_rmb + leg_pnl - (pos.cum_fees_rmb - exit_fee)
                        init_notional = pos.avg_entry_price * pos.multiplier * max(pos.initial_qty, 1)
                        spec = get_variety_spec(pos.product, pos.exchange)
                        closed_trades.append({
                            "position_id": pos.position_id,
                            "exchange": pos.exchange,
                            "product": pos.product,
                            "sector": spec.sector,
                            "contract": pos.contract,
                            "tq_symbol": pos.tq_symbol,
                            "right": pos.right,
                            "strike": pos.strike,
                            "entry_date": pos.entry_date,
                            "entry_bar_dt": pos.entry_bar_dt,
                            "exit_date": t_date,
                            "hold_days": pos.hold_trading_days,
                            "initial_qty": pos.initial_qty,
                            "final_exit_qty": pos.qty,
                            "entry_price": round(pos.avg_entry_price, 4),
                            "exit_price": round(sell_px, 4),
                            "peak_roi_pct": round(pos.peak_roi * 100.0, 2),
                            "net_pnl_rmb": round(total_net_pnl, 2),
                            "roi_pct": round((total_net_pnl / max(init_notional, 1.0)) * 100.0, 2),
                            "scale_count": pos.scale_count,
                            "roll_count": pos.roll_count,
                            "partial_tp": pos.partial_tp_done,
                            "exit_reason": "S3_ROLL_PROFIT_HARVEST",
                            "entry_iv": round(pos.entry_iv, 4),
                            "alpha_score": round(pos.entry_alpha_score, 4),
                        })
                        # Open rolled OTM runner
                        t_row = scale_act["new_target_row"]
                        rq = int(scale_act["new_qty"])
                        rpx = float(scale_act["new_buy_price"])
                        rmult = float(t_row["multiplier"])
                        rfee = float(t_row["fee_per_lot"])
                        rcost = rpx * rmult * rq
                        if cash >= rcost + rfee * rq:
                            cash -= (rcost + rfee * rq)
                            pos_seq += 1
                            f_px = float(cur_frow["fut_ref_price"])
                            atr_v = float(cur_frow.get("atr_14", pos.entry_atr) or pos.entry_atr)
                            r_stop = (
                                f_px - cfg.strategy.underlying_atr_stop * atr_v
                                if pos.right == "C"
                                else f_px + cfg.strategy.underlying_atr_stop * atr_v
                            )
                            rolled_new_positions.append(
                                OptionPosition(
                                    position_id=pos_seq,
                                    exchange=str(t_row["exchange"]),
                                    product=str(t_row["product"]),
                                    underlying_contract=str(t_row["underlying_contract"]),
                                    series_id=str(t_row["series_id"]),
                                    contract=str(t_row["contract"]),
                                    tq_symbol=str(t_row["tq_symbol"]),
                                    right=str(t_row["right"]),
                                    strike=float(t_row["strike"]),
                                    expiry_date=str(t_row["expiry_date"]),
                                    multiplier=rmult,
                                    option_tick=float(t_row["option_tick"]),
                                    fee_per_lot=rfee,
                                    entry_date=t_date,
                                    entry_bar_dt=t_date + " Roll",
                                    qty=rq,
                                    initial_qty=rq,
                                    reserved_qty=0,
                                    avg_entry_price=rpx,
                                    total_cost_rmb=rcost,
                                    cum_fees_rmb=rfee * rq,
                                    entry_fut_price=f_px,
                                    best_fut_price=f_px,
                                    entry_atr=atr_v,
                                    struct_stop=r_stop,
                                    entry_iv=float(t_row["iv"]) if np.isfinite(t_row["iv"]) else 0.0,
                                    entry_alpha_score=float(t_row["alpha_score"]),
                                    peak_opt_price=rpx,
                                    roll_count=1,
                                    legs_history=[{"date": t_date, "type": "BUY_S3_ROLL", "qty": rq, "price": rpx}],
                                )
                            )
                        continue

            surviving_positions.append(pos)

        open_positions = surviving_positions + rolled_new_positions

        # ------------------------------------------------------------------
        # STEP 3: End-of-Day Portfolio Valuation & Circuit Breaker Check
        # ------------------------------------------------------------------
        open_mv = 0.0
        for pos in open_positions:
            orow = day_opt_map.get(pos.tq_symbol)
            if orow is not None:
                mpx = float(orow["close"]) if float(orow["close"]) > 0 else float(orow["settlement"])
            else:
                mpx = pos.avg_entry_price
            open_mv += pos.current_market_value(mpx)

        equity = cash + open_mv
        day_ret = equity / max(prev_equity, 1.0) - 1.0
        prev_equity = equity
        equity_curve.append({
            "trade_date": t_date,
            "equity": round(equity, 2),
            "cash": round(cash, 2),
            "open_market_value": round(open_mv, 2),
            "open_positions": len(open_positions),
            "daily_return": day_ret,
        })

        # ------------------------------------------------------------------
        # STEP 4: Generate Day T EOD Watchlist for Day T+1 Execution
        # ------------------------------------------------------------------
        if day_ret <= -cfg.risk.max_daily_loss_pct:
            pending_watchlist = pd.DataFrame()  # Circuit breaker tripped for next morning
        else:
            pending_watchlist = filter_and_rank_watchlist(day_opt_raw, cfg.liquidity, cfg.strategy, score_col=score_col)

    return _summarize_backtest(cfg, experiment_tag, equity_curve, closed_trades)


def _empty_result(cfg: SystemConfig, tag: str) -> dict:
    return {
        "tag": tag,
        "metrics": {
            "initial_capital": cfg.risk.initial_capital,
            "ending_equity": cfg.risk.initial_capital,
            "total_return_pct": 0.0,
            "annualized_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "total_trades": 0,
            "win_rate_pct": 0.0,
            "avg_win_loss_ratio": 0.0,
            "profit_factor": 0.0,
            "avg_hold_days": 0.0,
            "expectancy_rmb": 0.0,
        },
        "equity_df": pd.DataFrame(),
        "trades_df": pd.DataFrame(),
        "variety_df": pd.DataFrame(),
        "exit_reasons_df": pd.DataFrame(),
    }


def _summarize_backtest(cfg: SystemConfig, tag: str, equity_curve: list[dict], closed_trades: list[dict]) -> dict:
    eq_df = pd.DataFrame(equity_curve)
    tr_df = pd.DataFrame(closed_trades)

    init_cap = float(cfg.risk.initial_capital)
    end_eq = float(eq_df["equity"].iloc[-1]) if not eq_df.empty else init_cap
    tot_ret = (end_eq / init_cap - 1.0) * 100.0
    n_days = max(len(eq_df), 1)
    ann_ret = ((end_eq / init_cap) ** (252.0 / n_days) - 1.0) * 100.0 if end_eq > 0 else -100.0

    eq_series = eq_df["equity"].to_numpy(dtype=float)
    peaks = np.maximum.accumulate(eq_series)
    dd = (eq_series - peaks) / np.maximum(peaks, 1.0)
    eq_df["drawdown_pct"] = np.round(dd * 100.0, 3)
    max_dd = abs(float(dd.min())) * 100.0 if len(dd) else 0.0

    rets = eq_df["daily_return"].to_numpy(dtype=float)
    rf_daily = cfg.strategy.risk_free_rate / 252.0
    ex_rets = rets - rf_daily
    std_r = float(np.std(ex_rets, ddof=1)) if len(ex_rets) > 2 else 0.0
    sharpe = (float(np.mean(ex_rets)) / std_r) * math.sqrt(252.0) if std_r > 1e-9 else 0.0

    downside = ex_rets[ex_rets < 0]
    down_std = float(np.sqrt(np.mean(downside ** 2))) if len(downside) > 0 else 0.0
    sortino = (float(np.mean(ex_rets)) / down_std) * math.sqrt(252.0) if down_std > 1e-9 else 0.0
    calmar = ann_ret / max_dd if max_dd > 0.05 else (ann_ret if ann_ret > 0 else 0.0)

    n_trades = len(tr_df)
    if n_trades > 0:
        wins = tr_df.loc[tr_df["net_pnl_rmb"] > 0, "net_pnl_rmb"]
        losses = tr_df.loc[tr_df["net_pnl_rmb"] <= 0, "net_pnl_rmb"]
        win_rate = (len(wins) / n_trades) * 100.0
        avg_win = float(wins.mean()) if not wins.empty else 0.0
        avg_loss = abs(float(losses.mean())) if not losses.empty else 0.0
        wl_ratio = avg_win / avg_loss if avg_loss > 1e-6 else (9.99 if avg_win > 0 else 0.0)
        gross_win = float(wins.sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses.sum())) if not losses.empty else 0.0
        pf = gross_win / gross_loss if gross_loss > 1e-6 else (9.99 if gross_win > 0 else 0.0)
        avg_hold = float(tr_df["hold_days"].mean())
        expectancy = float(tr_df["net_pnl_rmb"].mean())

        variety_df = (
            tr_df.groupby(["exchange", "product", "sector"], as_index=False)
            .agg(
                trades=("position_id", "count"),
                net_pnl_rmb=("net_pnl_rmb", "sum"),
                win_rate_pct=("net_pnl_rmb", lambda s: round((s > 0).mean() * 100.0, 1)),
                avg_roi_pct=("roi_pct", "mean"),
                max_roi_pct=("roi_pct", "max"),
            )
            .sort_values("net_pnl_rmb", ascending=False)
        )
        exit_reasons_df = (
            tr_df.groupby("exit_reason", as_index=False)
            .agg(
                trades=("position_id", "count"),
                net_pnl_rmb=("net_pnl_rmb", "sum"),
                avg_roi_pct=("roi_pct", "mean"),
                avg_hold_days=("hold_days", "mean"),
            )
            .sort_values("trades", ascending=False)
        )
    else:
        win_rate = wl_ratio = pf = avg_hold = expectancy = 0.0
        variety_df = pd.DataFrame()
        exit_reasons_df = pd.DataFrame()

    return {
        "tag": tag,
        "metrics": {
            "initial_capital": round(init_cap, 2),
            "ending_equity": round(end_eq, 2),
            "total_return_pct": round(tot_ret, 2),
            "annualized_return_pct": round(ann_ret, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio": round(sharpe, 2),
            "sortino_ratio": round(sortino, 2),
            "calmar_ratio": round(calmar, 2),
            "total_trades": n_trades,
            "win_rate_pct": round(win_rate, 2),
            "avg_win_loss_ratio": round(wl_ratio, 2),
            "profit_factor": round(pf, 2),
            "avg_hold_days": round(avg_hold, 2),
            "expectancy_rmb": round(expectancy, 2),
        },
        "equity_df": eq_df,
        "trades_df": tr_df,
        "variety_df": variety_df,
        "exit_reasons_df": exit_reasons_df,
    }


def run_all_five_experiment_suites(
    fut_feat: pd.DataFrame,
    enriched_opt: pd.DataFrame,
    base_cfg: SystemConfig,
    futures_15m: Optional[pd.DataFrame] = None,
    options_15m: Optional[pd.DataFrame] = None,
    oos_split_date: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    _index_cache: Optional[dict] = None,
) -> dict:
    """Execute systematic empirical backtest suites (including Suite 6 AKShare Fundamental Ablation)."""
    results: dict[str, dict] = {
        "exp1_valuation": {},
        "exp2_grid_9": {},
        "exp3_entry_timing": {},
        "exp4_exit_rules": {},
        "exp5_scaling": {},
        "exp6_fundamental": {},
        "walk_forward": {},
    }
    idx_cache = _index_cache or _build_fast_index_cache(fut_feat, enriched_opt, futures_15m, options_15m)

    # --- Suite 1: Valuation Model Ablation (M0 vs M1 vs M2 vs M3 vs M4) ---
    for m_name in ("M0_Legacy", "M1_SmileOnly", "M2_VRPConeOnly", "M3_DualResonance", "M4_TripleResonance"):
        cfg_m = replace(base_cfg, strategy=replace(base_cfg.strategy, valuation_model=m_name))
        results["exp1_valuation"][m_name] = run_portfolio_backtest(
            fut_feat, enriched_opt, cfg_m, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=m_name, _index_cache=idx_cache
        )

    # --- Suite 2: DTE x |Delta| 9-Grid Optimization ---
    dte_buckets = [("DTE_05_15", (5, 15)), ("DTE_15_45", (15, 45)), ("DTE_45_90", (45, 90))]
    delta_buckets = [("Delta_10_20", (0.10, 0.20)), ("Delta_20_35", (0.20, 0.35)), ("Delta_35_55", (0.35, 0.55))]
    for dte_label, dte_rng in dte_buckets:
        for del_label, del_rng in delta_buckets:
            key = f"{dte_label}__{del_label}"
            otm_flag = False if del_rng[1] > 0.50 else True
            cfg_g = replace(
                base_cfg,
                strategy=replace(base_cfg.strategy, dte_range=dte_rng, abs_delta_range=del_rng, otm_only=otm_flag),
            )
            results["exp2_grid_9"][key] = run_portfolio_backtest(
                fut_feat, enriched_opt, cfg_g, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=key, _index_cache=idx_cache
            )

    # --- Suite 3: Entry Timing & Volume Resonance Sensitivity ---
    entry_variants = [
        ("EOD_NextOpen_Vol1.0", "EOD_NextOpen", 1.0),
        ("EOD_NextOpen_Vol1.3", "EOD_NextOpen", 1.3),
        ("Intraday_Breakout_Vol1.1", "Intraday_Breakout", 1.1),
        ("Intraday_Breakout_Vol1.3", "Intraday_Breakout", 1.3),
        ("Intraday_Breakout_Vol1.6", "Intraday_Breakout", 1.6),
    ]
    for label, emode, vratio in entry_variants:
        cfg_e = replace(base_cfg, strategy=replace(base_cfg.strategy, entry_mode=emode, min_volume_ratio=vratio))
        results["exp3_entry_timing"][label] = run_portfolio_backtest(
            fut_feat, enriched_opt, cfg_e, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=label, _index_cache=idx_cache
        )

    # --- Suite 4: Exit Rules Matrix (Fixed Holding 1..20d vs Composite State Machine) ---
    for h_days in (1, 2, 3, 5, 8, 10, 15, 20):
        tag = f"Fixed_{h_days:02d}D"
        cfg_x = replace(
            base_cfg,
            strategy=replace(base_cfg.strategy, exit_mode="Fixed_N", fixed_hold_days=h_days, scaling_mode="S0_SingleShot"),
        )
        results["exp4_exit_rules"][tag] = run_portfolio_backtest(
            fut_feat, enriched_opt, cfg_x, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=tag, _index_cache=idx_cache
        )
    cfg_comp_s0 = replace(base_cfg, strategy=replace(base_cfg.strategy, exit_mode="E_Composite", scaling_mode="S0_SingleShot"))
    results["exp4_exit_rules"]["E_Composite"] = run_portfolio_backtest(
        fut_feat, enriched_opt, cfg_comp_s0, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag="E_Composite", _index_cache=idx_cache
    )

    # --- Suite 5: Position Scaling & Roll-Up/Down PK (S0 vs S1 vs S2 vs S3) ---
    for s_mode in ("S0_SingleShot", "S1_SplitConfirm", "S2_ProfitPyramid", "S3_ProfitRoll"):
        cfg_s = replace(base_cfg, strategy=replace(base_cfg.strategy, scaling_mode=s_mode, exit_mode="E_Composite"))
        results["exp5_scaling"][s_mode] = run_portfolio_backtest(
            fut_feat, enriched_opt, cfg_s, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=s_mode, _index_cache=idx_cache
        )

    # --- Suite 6: AKShare (>= 1.20.73) Fundamental & Carry Triple-Resonance Ablation ---
    fund_variants = [
        ("M3_PureTechSurface", "M3_DualResonance"),
        ("M4a_Plus_AKShare_Inv", "M4a_InventoryOnly"),
        ("M4b_Plus_TermCarry", "M4b_CarryOnly"),
        ("M4c_Plus_OI_Flow", "M4c_OIFlowOnly"),
        ("M4_TripleResonance", "M4_TripleResonance"),
    ]
    for f_label, v_mod in fund_variants:
        cfg_f = replace(base_cfg, strategy=replace(base_cfg.strategy, valuation_model=v_mod))
        results["exp6_fundamental"][f_label] = run_portfolio_backtest(
            fut_feat, enriched_opt, cfg_f, futures_15m, options_15m, start_date=start_date, end_date=end_date, experiment_tag=f_label, _index_cache=idx_cache
        )

    # Pick overall champion configuration from empirical Sharpe + Calmar composite rank
    best_s_mode = max(
        results["exp5_scaling"].items(),
        key=lambda kv: kv[1]["metrics"]["sharpe_ratio"] + 0.35 * kv[1]["metrics"]["calmar_ratio"],
    )[0]
    champion_cfg = replace(base_cfg, strategy=replace(base_cfg.strategy, scaling_mode=best_s_mode, exit_mode="E_Composite"))
    results["champion"] = results["exp5_scaling"][best_s_mode]
    results["champion_config"] = champion_cfg

    # --- Walk-Forward In-Sample vs Out-of-Sample Split Check ---
    window_dates = [
        d for d in idx_cache["all_dates"]
        if (start_date is None or d >= start_date) and (end_date is None or d <= end_date)
    ]
    split_dt = oos_split_date or window_dates[len(window_dates) * 2 // 3]
    is_end = min(split_dt, end_date) if end_date else split_dt
    oos_start = max(split_dt, start_date) if start_date else split_dt
    results["walk_forward"]["in_sample"] = run_portfolio_backtest(
        fut_feat, enriched_opt, champion_cfg, futures_15m, options_15m, start_date=start_date, end_date=is_end, experiment_tag=f"IS_<=_{split_dt}", _index_cache=idx_cache
    )
    results["walk_forward"]["out_of_sample"] = run_portfolio_backtest(
        fut_feat, enriched_opt, champion_cfg, futures_15m, options_15m, start_date=oos_start, end_date=end_date, experiment_tag=f"OOS_>=_{split_dt}", _index_cache=idx_cache
    )
    return results
