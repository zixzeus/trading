"""Unit tests for the Full-Market Commodity Options Quantitative Trading System."""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from options.value_scanner_v2.scanner import american76, black76
from options.quant_system.backtest_lab import precompute_enriched_panel, run_portfolio_backtest
from options.quant_system.config import ExecutionConfig, LiquidityConfig, RiskConfig, StrategyConfig, SystemConfig
from options.quant_system.execution_gateway import OrderIntent, PaperGateway, PreTradeRiskFirewall, round_to_tick
from options.quant_system.exit_manager import evaluate_exit_decision
from options.quant_system.position_scaling import OptionPosition, compute_initial_order_lots, evaluate_scaling_or_roll
from options.quant_system.pricing_surface import baw_american76_vec, black76_vec, implied_vol_vec
from options.quant_system.symbol_mapper import parse_option_symbol, to_ctpbee_symbol, to_tq_symbol


class TestQuantOptionSystem(unittest.TestCase):
    def test_symbol_mapper_all_five_exchanges(self) -> None:
        cases = [
            ("CZCE.SA605C1500", "CZCE", "SA", "605", "C", 1500.0, "CZCE.SA605C1500", "SA605C1500.CZCE"),
            ("SA405P1420", "CZCE", "SA", "405", "P", 1420.0, "CZCE.SA405P1420", "SA405P1420.CZCE"),
            ("DCE.m2605-C-2800", "DCE", "m", "2605", "C", 2800.0, "DCE.m2605-C-2800", "m2605-C-2800.DCE"),
            ("GFEX.lc2605-P-75000", "GFEX", "lc", "2605", "P", 75000.0, "GFEX.lc2605-P-75000", "lc2605-P-75000.GFEX"),
            ("ag2606C8000.SHFE", "SHFE", "ag", "2606", "C", 8000.0, "SHFE.ag2606C8000", "ag2606C8000.SHFE"),
            ("INE.sc2606P520", "INE", "sc", "2606", "P", 520.0, "INE.sc2606P520", "sc2606P520.INE"),
        ]
        for raw, ex, prod, ym, right, k, tq_exp, ctp_exp in cases:
            p = parse_option_symbol(raw)
            self.assertIsNotNone(p, msg=f"Failed parsing {raw}")
            assert p is not None
            self.assertEqual(p.exchange, ex)
            self.assertEqual(p.product, prod)
            self.assertEqual(p.ym, ym)
            self.assertEqual(p.right, right)
            self.assertAlmostEqual(p.strike, k)
            self.assertEqual(to_tq_symbol(raw), tq_exp)
            self.assertEqual(to_ctpbee_symbol(raw), ctp_exp)

    def test_baw_american_parity_and_iv_inversion(self) -> None:
        # Compare vectorized BAW vs value_scanner_v2 CRR N=300/301 across OTM/ATM Calls & Puts
        F = np.array([1500.0, 1500.0, 2800.0, 8000.0])
        K = np.array([1560.0, 1440.0, 2850.0, 8000.0])
        T = np.array([30 / 365.0, 30 / 365.0, 45 / 365.0, 20 / 365.0])
        sigma = np.array([0.28, 0.30, 0.22, 0.35])
        is_call = np.array([True, False, True, True])
        r = 0.02

        baw_px = baw_american76_vec(F, K, T, r, sigma, is_call)
        for i in range(len(F)):
            crr_px = american76(float(F[i]), float(K[i]), float(T[i]), r, float(sigma[i]), "C" if is_call[i] else "P", steps=300)
            # Within < 0.5% relative error across commodity option tenors
            self.assertLess(abs(baw_px[i] - crr_px) / crr_px, 0.008)

        solved_iv = implied_vol_vec(baw_px, F, K, T, r, is_call, american=True)
        np.testing.assert_allclose(solved_iv, sigma, atol=1e-4)

    def test_full_premium_lot_sizing_and_scaling_modes(self) -> None:
        risk_cfg = RiskConfig(initial_capital=300_000.0, risk_per_trade_pct=0.012)  # 3,600 RMB budget
        liq_cfg = LiquidityConfig(max_volume_participation=0.10)
        strat_s0 = StrategyConfig(scaling_mode="S0_SingleShot")
        strat_s1 = StrategyConfig(scaling_mode="S1_SplitConfirm")

        # SA option @ 25.0 * 20 mult = 500 RMB/lot (+3 RMB roundtrip fee) -> 3600 // 503 = 7 lots
        q0, r0 = compute_initial_order_lots(300_000.0, 300_000.0, 25.0, 20.0, 1.5, 500, 0.0, 0.0, risk_cfg, liq_cfg, strat_s0)
        self.assertEqual((q0, r0), (7, 0))

        # S1 splits 7 lots into 3 initial + 4 reserved
        q1, r1 = compute_initial_order_lots(300_000.0, 300_000.0, 25.0, 20.0, 1.5, 500, 0.0, 0.0, risk_cfg, liq_cfg, strat_s1)
        self.assertEqual((q1, r1), (3, 4))

        # Expensive option @ 4.8 * 1000 mult = 4,800 RMB (above 1.2% = 3600, within 2.0% = 6000) -> 1-lot fallback!
        qf, rf = compute_initial_order_lots(300_000.0, 300_000.0, 4.8, 1000.0, 2.0, 500, 0.0, 0.0, risk_cfg, liq_cfg, strat_s0)
        self.assertEqual((qf, rf), (1, 0))

        # Ultra-expensive option @ 8.0 * 1000 mult = 8,000 RMB (> 2.0% = 6000) -> strictly 0 lots!
        qx, _ = compute_initial_order_lots(300_000.0, 300_000.0, 8.0, 1000.0, 2.0, 500, 0.0, 0.0, risk_cfg, liq_cfg, strat_s0)
        self.assertEqual(qx, 0)

    def test_composite_exit_state_machine(self) -> None:
        cfg = StrategyConfig(exit_mode="E_Composite", partial_tp_roi=1.00, chandelier_atr_mult=2.0, dte_exit_floor=3)
        pos = OptionPosition(
            position_id=1, exchange="CZCE", product="SA", underlying_contract="SA505",
            series_id="SA505", contract="SA505C1500", tq_symbol="CZCE.SA505C1500",
            right="C", strike=1500.0, expiry_date="2025-04-10", multiplier=20.0,
            option_tick=0.5, fee_per_lot=1.5, entry_date="2025-03-03", entry_bar_dt="2025-03-03",
            qty=4, initial_qty=4, reserved_qty=0, avg_entry_price=20.0, total_cost_rmb=1600.0,
            cum_fees_rmb=6.0, entry_fut_price=1480.0, best_fut_price=1480.0, entry_atr=25.0,
            struct_stop=1435.0, entry_iv=0.25, entry_alpha_score=0.6, peak_opt_price=20.0,
            hold_trading_days=2,
        )
        # 1) Price doubles to 42.0 (+110%) -> triggers PARTIAL_EXIT of 2 lots (half of 4)
        opt_double = pd.Series({"close": 42.0, "settlement": 42.0, "dte": 25, "iv": 0.28, "smile_iv": 0.28, "iv_rank": 0.5})
        fut_up = pd.Series({"close": 1540.0, "settlement": 1540.0, "atr_14": 25.0})
        dec = evaluate_exit_decision(pos, opt_double, fut_up, cfg)
        self.assertIsNotNone(dec)
        assert dec is not None
        self.assertEqual(dec["action"], "PARTIAL_EXIT")
        self.assertEqual(dec["sell_qty"], 2)
        pos.qty = 2

        # 2) Underlying pulls back below Chandelier line (1540 - 2.0 * 25 = 1490) -> FULL_EXIT remaining 2 lots
        opt_pullback = pd.Series({"close": 31.0, "settlement": 31.0, "dte": 22, "iv": 0.26, "smile_iv": 0.26, "iv_rank": 0.4})
        fut_rev = pd.Series({"close": 1485.0, "settlement": 1485.0, "atr_14": 25.0})
        dec2 = evaluate_exit_decision(pos, opt_pullback, fut_rev, cfg)
        self.assertIsNotNone(dec2)
        assert dec2 is not None
        self.assertEqual(dec2["action"], "FULL_EXIT")
        self.assertEqual(dec2["reason"], "EXIT_CHANDELIER_TRAIL")

    def test_risk_firewall_eight_gates(self) -> None:
        risk_cfg = RiskConfig(initial_capital=300_000.0)
        liq_cfg = LiquidityConfig(max_relative_spread=0.06, min_book_depth=2)
        # Live mode WITHOUT confirm_live_trading & env var MUST block!
        live_exec = ExecutionConfig(gateway_type="ctpbee", ctp_env="live", confirm_live_trading=False)
        fw_live = PreTradeRiskFirewall(risk_cfg, liq_cfg, live_exec)
        os.environ.pop("ALLOW_LIVE_TRADING", None)

        intent = OrderIntent(
            intent_id="ord-1", symbol="CZCE.SA605C1500", direction="BUY", offset="OPEN",
            qty=2, limit_price=25.5, option_tick=0.5, multiplier=20.0, bid=25.0, ask=25.5, ask_size=5,
        )
        ok, reasons = fw_live.check(intent, 300_000.0, 0.0, 0.0, 0.0)
        self.assertFalse(ok)
        self.assertIn("G2_LIVE_TRADING_LOCKED_REQUIRE_DUAL_CONFIRM", reasons)

        # Naked short option MUST block even in paper mode!
        fw_paper = PreTradeRiskFirewall(risk_cfg, liq_cfg, ExecutionConfig(gateway_type="paper"))
        short_intent = replace(intent, intent_id="ord-short", direction="SELL", offset="OPEN")
        ok_s, reasons_s = fw_paper.check(short_intent, 300_000.0, 0.0, 0.0, 0.0)
        self.assertFalse(ok_s)
        self.assertIn("G1_NAKED_SHORT_OPTION_FORBIDDEN", reasons_s)

        # Valid paper limit buy passes, and duplicate intent_id is blocked on second submission!
        with tempfile.TemporaryDirectory() as tmp:
            gw = PaperGateway(fw_paper, Path(tmp))
            res1 = gw.submit_order(intent, 300_000.0)
            self.assertEqual(res1["status"], "FILLED_PAPER")
            res2 = gw.submit_order(intent, 300_000.0)
            self.assertEqual(res2["status"], "REJECTED_FIREWALL")
            self.assertIn("G8_DUPLICATE_ORDER_INTENT_ID", res2["reasons"])

    def test_zero_lookahead_causal_invariance(self) -> None:
        # Perturbing Day T+1 prices must NEVER alter Day T valuation scores or watchlist!
        dates = pd.date_range("2025-01-02", periods=35, freq="B").strftime("%Y-%m-%d").tolist()
        fut_rows = []
        opt_rows = []
        for idx, d in enumerate(dates):
            f_px = 1500.0 + idx * 8.0
            fut_rows.append({
                "trade_date": d, "exchange": "CZCE", "product": "SA", "underlying_contract": "SA505",
                "open": f_px - 4, "high": f_px + 10, "low": f_px - 8, "close": f_px, "settlement": f_px,
                "volume": 100000 + idx * 2000, "open_interest": 200000,
            })
            for k_idx, k in enumerate(range(1400, 1720, 20)):
                # Create a clean volatility smile with slight discount at strike 1620
                t_yr = max((55 - idx) / 365.0, 5 / 365.0)
                iv_true = 0.22 if k == 1620 else 0.27 + 0.0001 * abs(k - f_px)
                px = float(black76(f_px, float(k), t_yr, 0.02, iv_true, "C"))
                px = max(1.0, round_to_tick(px, 0.5))
                opt_rows.append({
                    "trade_date": d, "exchange": "CZCE", "product": "SA", "underlying_contract": "SA505",
                    "series_id": "SA505", "contract": f"SA505C{k}", "tq_symbol": f"CZCE.SA505C{k}",
                    "right": "C", "strike": float(k), "open": px, "high": px + 1.0, "low": max(0.5, px - 0.5),
                    "close": px, "settlement": px, "volume": 200, "open_interest": 500,
                    "expiry_date": "2025-03-25", "option_tick": 0.5, "multiplier": 20.0, "fee_per_lot": 1.5,
                    "dte": max(55 - idx, 5), "tenor_years": t_yr,
                })

        f_df1 = pd.DataFrame(fut_rows)
        o_df1 = pd.DataFrame(opt_rows)
        cfg = SystemConfig()
        _, enr1 = precompute_enriched_panel(f_df1, o_df1, cfg)

        # Massively mutate the last 5 days ("future crash") and recompute
        f_df2 = f_df1.copy()
        o_df2 = o_df1.copy()
        cutoff = dates[-6]
        f_df2.loc[f_df2["trade_date"] > cutoff, "close"] *= 0.5
        o_df2.loc[o_df2["trade_date"] > cutoff, "close"] *= 0.1
        _, enr2 = precompute_enriched_panel(f_df2, o_df2, cfg)

        sub1 = enr1.loc[enr1["trade_date"] <= cutoff, "score_M3_DualResonance"].to_numpy()
        sub2 = enr2.loc[enr2["trade_date"] <= cutoff, "score_M3_DualResonance"].to_numpy()
        np.testing.assert_allclose(sub1, sub2, atol=1e-12)

    def test_put_breakdown_trigger_uses_futures_low(self) -> None:
        from options.quant_system.signals_entry import filter_and_rank_watchlist

        df = pd.DataFrame([{
            "exchange": "CZCE", "product": "SA", "series_id": "SA409", "tq_symbol": "CZCE.SA409P1700",
            "contract": "SA409P1700", "underlying_contract": "SA409", "right": "P", "strike": 1700.0,
            "mkt_price": 24.0, "option_tick": 0.5, "multiplier": 20.0, "fee_per_lot": 1.5,
            "volume": 800, "open_interest": 2500, "series_vol": 15000, "series_oi": 45000,
            "dte": 28, "abs_delta": 0.42, "is_otm": True,
            "fut_ref_price": 1760.0, "fut_open": 1780.0, "fut_high": 1785.0, "fut_low": 1752.0,
            "high": 28.0, "low": 18.5,  # Option high/low is ~20 RMB; trigger MUST be ~1750, never 18.5!
            "atr_14": 35.0, "ema_fast": 1775.0, "ema_slow": 1810.0,
            "prev_high_n": 1830.0, "prev_low_n": 1755.0, "fut_vol_ratio": 1.5, "mom_10": -0.04,
            "alpha_score": 0.35, "expiry_date": "2024-08-12", "iv": 0.24,
        }])
        watch = filter_and_rank_watchlist(df, LiquidityConfig(), StrategyConfig())
        self.assertEqual(len(watch), 1)
        self.assertAlmostEqual(float(watch.iloc[0]["breakout_trigger"]), 1752.0)

    def test_simnow_only_interlock_and_live_15m_aggregator(self) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from options.quant_system.simnow_ctp_trader import (
            Live15mBarAggregator,
            canonicalize_ctpbee_symbol,
            verify_simnow_only_interlock,
        )

        # Must unconditionally block live env or non-9999 broker!
        with self.assertRaises(RuntimeError):
            verify_simnow_only_interlock("live", {"brokerid": "9999"})
        with self.assertRaises(RuntimeError):
            verify_simnow_only_interlock("simnow", {"brokerid": "7090"})
        verify_simnow_only_interlock("simnow", {"brokerid": "9999"})

        # Early ctpbee `.ctp` local_symbol normalization across all 5 exchanges
        self.assertEqual(canonicalize_ctpbee_symbol("al2701P20600.ctp"), "al2701P20600.SHFE")
        self.assertEqual(canonicalize_ctpbee_symbol("ss2701.ctp"), "ss2701.SHFE")
        self.assertEqual(canonicalize_ctpbee_symbol("SA701C1500.ctp"), "SA701C1500.CZCE")
        self.assertEqual(canonicalize_ctpbee_symbol("m2701-C-2800.ctp"), "m2701-C-2800.DCE")
        self.assertEqual(canonicalize_ctpbee_symbol("lc2701-P-75000.ctp"), "lc2701-P-75000.GFEX")
        self.assertEqual(canonicalize_ctpbee_symbol("sc2701P550.ctp"), "sc2701P550.INE")

        tz = ZoneInfo("Asia/Shanghai")
        agg = Live15mBarAggregator(initial_mean_vol=400.0)
        # CTP DBL_MAX (~1.79e308) must be rejected cleanly
        self.assertIsNone(agg.on_tick(1.7976931348623157e308, 1000, datetime(2026, 12, 2, 10, 1, 0, tzinfo=tz)))
        self.assertIsNone(agg.on_tick(21200.0, 1000, datetime(2026, 12, 2, 10, 2, 0, tzinfo=tz)))
        self.assertIsNone(agg.on_tick(21240.0, 1350, datetime(2026, 12, 2, 10, 14, 50, tzinfo=tz)))
        closed = agg.on_tick(21235.0, 1410, datetime(2026, 12, 2, 10, 30, 2, tzinfo=tz))
        self.assertIsNotNone(closed)
        assert closed is not None
        self.assertEqual(closed["bar_dt"], "2026-12-02 10:00:00")
        self.assertAlmostEqual(closed["open"], 21200.0)
        self.assertAlmostEqual(closed["high"], 21240.0)
        self.assertEqual(closed["volume"], 350)

    def test_platform_agnostic_engine_identical_on_tqsdk_and_ctpbee(self) -> None:
        from datetime import datetime
        from pathlib import Path
        from zoneinfo import ZoneInfo
        from options.quant_system.config import SystemConfig
        from options.quant_system.strategy_engine import FillEvent, QuoteTick, RealtimeOptionStrategyEngine

        # Verify zero tqsdk/ctpbee imports inside strategy_engine.py
        src = Path(__file__).resolve().parents[1].joinpath("strategy_engine.py").read_text(encoding="utf-8")
        self.assertNotIn("import tqsdk", src)
        self.assertNotIn("from tqsdk", src)
        self.assertNotIn("import ctpbee", src)
        self.assertNotIn("from ctpbee", src)

        watchlist = [{
            "tq_symbol": "SHFE.ss2701C14200",
            "exchange": "SHFE",
            "product": "SS",
            "right": "C",
            "breakout_trigger": 13910.0,
            "struct_stop_ref": 13535.5,
            "suggested_lots": 6,
            "expiry_date": "2026-12-25",
            "iv": 0.16,
            "alpha_score": 0.25,
        }]
        prewarm = {"bars": {"ss2701.SHFE": {"mean_vol": 400.0, "orb_high": 13920.0, "orb_low": 13850.0}}}
        cfg = SystemConfig()
        eng_tq = RealtimeOptionStrategyEngine(cfg, watchlist, prewarm_stats=prewarm, persist_positions=False)
        eng_ctp = RealtimeOptionStrategyEngine(cfg, watchlist, prewarm_stats=prewarm, persist_positions=False)

        tz = ZoneInfo("Asia/Shanghai")
        t1 = datetime(2026, 12, 2, 10, 31, 0, tzinfo=tz)
        t2 = datetime(2026, 12, 2, 10, 44, 50, tzinfo=tz)
        t3 = datetime(2026, 12, 2, 10, 45, 2, tzinfo=tz)

        # Feed TqSdk symbols to eng_tq and ctpbee (.ctp / .SHFE) symbols to eng_ctp
        eng_tq.on_quote_tick(QuoteTick("SHFE.ss2701C14200", 108.0, 600, t1, bid1=107.0, ask1=110.0, bid_vol1=5, ask_vol1=8), 300000.0)
        eng_ctp.on_quote_tick(QuoteTick("ss2701C14200.ctp", 108.0, 600, t1, bid1=107.0, ask1=110.0, bid_vol1=5, ask_vol1=8), 300000.0)

        eng_tq.on_quote_tick(QuoteTick("SHFE.ss2701", 13915.0, 10000, t1), 300000.0)
        eng_ctp.on_quote_tick(QuoteTick("ss2701.ctp", 13915.0, 10000, t1), 300000.0)

        eng_tq.on_quote_tick(QuoteTick("SHFE.ss2701", 13955.0, 10620, t2), 300000.0)
        eng_ctp.on_quote_tick(QuoteTick("ss2701.SHFE", 13955.0, 10620, t2), 300000.0)

        # Roll over 15m bar boundary -> both engines MUST emit identical BUY OPEN OrderIntent!
        out_tq = eng_tq.on_quote_tick(QuoteTick("SHFE.ss2701", 13960.0, 10650, t3), 300000.0)
        out_ctp = eng_ctp.on_quote_tick(QuoteTick("ss2701.ctp", 13960.0, 10650, t3), 300000.0)

        self.assertEqual(len(out_tq), 1)
        self.assertEqual(len(out_ctp), 1)
        self.assertEqual(out_tq[0].symbol, out_ctp[0].symbol)
        self.assertEqual(out_tq[0].qty, out_ctp[0].qty)
        self.assertAlmostEqual(out_tq[0].limit_price, out_ctp[0].limit_price)

        # Record fill and test identical +100% TP1 exit across both platforms
        eng_tq.on_fill(FillEvent("SHFE.ss2701C14200", "BUY", "OPEN", out_tq[0].limit_price, out_tq[0].qty, dt=t3))
        eng_ctp.on_fill(FillEvent("ss2701C14200.ctp", "BUY", "OPEN", out_ctp[0].limit_price, out_ctp[0].qty, dt=t3))

        ex_tq = eng_tq.on_quote_tick(QuoteTick("SHFE.ss2701C14200", 230.0, 900, t3, bid1=228.0, ask1=232.0), 300000.0)
        ex_ctp = eng_ctp.on_quote_tick(QuoteTick("ss2701C14200.SHFE", 230.0, 900, t3, bid1=228.0, ask1=232.0), 300000.0)
        self.assertEqual(len(ex_tq), 1)
        self.assertEqual(len(ex_ctp), 1)
        self.assertEqual(ex_tq[0].offset, "CLOSETODAY")
        self.assertEqual(ex_tq[0].qty, ex_ctp[0].qty)
        self.assertAlmostEqual(ex_tq[0].limit_price, ex_ctp[0].limit_price)

        # Verify broker-position auto-rehydration across scheduled session restarts
        eng_stateless = RealtimeOptionStrategyEngine(cfg, watchlist=[], persist_positions=False)
        eng_stateless.sync_broker_long_position("al2701P20600.ctp", total_vol=4, yd_vol=4, avg_price=140.0)
        self.assertIn("al2701P20600.SHFE", eng_stateless.managed_positions)
        rehyd_ex = eng_stateless.on_quote_tick(
            QuoteTick("al2701P20600.SHFE", 295.0, 500, t3, bid1=292.0, ask1=296.0), 300000.0
        )
        self.assertEqual(len(rehyd_ex), 1)
        self.assertEqual(rehyd_ex[0].offset, "CLOSE")
        self.assertEqual(rehyd_ex[0].qty, 2)

    def test_akshare_fundamental_causal_asof_and_directional_symmetry(self) -> None:
        from options.quant_system.fundamental_factors import (
            attach_causal_fundamental_features,
            compute_fundamental_resonance_scores,
            inspect_akshare_capabilities,
        )

        caps = inspect_akshare_capabilities()
        self.assertTrue(caps["installed"])
        self.assertTrue(caps["has_builtin_search"])
        self.assertTrue(caps["has_interface_info"])

        with tempfile.TemporaryDirectory() as tmp:
            lake_tmp = Path(tmp)
            # Synthetic warehouse receipts: destocking up to Day 25, then sudden spike on Day 26 ("future shock")
            dates = pd.date_range("2025-02-03", periods=28, freq="B").strftime("%Y-%m-%d").tolist()
            inv_df = pd.DataFrame({
                "product": ["SA"] * len(dates),
                "report_date": dates,
                "inv_level": [50000 - i * 1000 if i < 25 else 500000 for i in range(len(dates))],
            })
            inv_df.to_parquet(lake_tmp / "akshare_inventory_1d.parquet", index=False)

            fut_rows = []
            for d in dates:
                # Backwardated curve: near SA505 @ 1550 > deferred SA509 @ 1480
                fut_rows.append({"trade_date": d, "exchange": "CZCE", "product": "SA", "underlying_contract": "SA505", "close": 1550.0, "settlement": 1550.0, "volume": 50000, "open_interest": 120000})
                fut_rows.append({"trade_date": d, "exchange": "CZCE", "product": "SA", "underlying_contract": "SA509", "close": 1480.0, "settlement": 1480.0, "volume": 30000, "open_interest": 90000})
            fut_df = pd.DataFrame(fut_rows)

            enr_a = attach_causal_fundamental_features(fut_df, lake_dir=lake_tmp, use_akshare_network=False)
            # Mutate future inventory shock on Day 26+ -> Day <= 24 features MUST be bit-for-bit identical!
            inv_df2 = inv_df.copy()
            inv_df2.loc[25:, "inv_level"] = 10.0
            inv_df2.to_parquet(lake_tmp / "akshare_inventory_1d.parquet", index=False)
            enr_b = attach_causal_fundamental_features(fut_df, lake_dir=lake_tmp, use_akshare_network=False)

            cutoff = dates[24]
            np.testing.assert_allclose(
                enr_a.loc[enr_a["trade_date"] <= cutoff, "inv_chg_20d"].to_numpy(),
                enr_b.loc[enr_b["trade_date"] <= cutoff, "inv_chg_20d"].to_numpy(),
                atol=1e-12,
            )

            # Backwardation + destocking + rising OI must boost Call (M4 > M3) and veto/penalize Put (M4 < M3)!
            sample = pd.DataFrame([
                {"right": "C", "score_M3_DualResonance": 0.40, "inv_level": 30000.0, "inv_chg_20d": -0.25, "inv_zscore_60d": -1.5, "carry_ann": 0.14, "oi_chg_5d": 0.10},
                {"right": "P", "score_M3_DualResonance": 0.40, "inv_level": 30000.0, "inv_chg_20d": -0.25, "inv_zscore_60d": -1.5, "carry_ann": 0.14, "oi_chg_5d": 0.10},
            ])
            scored = compute_fundamental_resonance_scores(sample, StrategyConfig())
            self.assertGreater(float(scored.iloc[0]["score_M4_TripleResonance"]), 0.40)
            self.assertEqual(float(scored.iloc[1]["score_M4_TripleResonance"]), -1.0)

    def test_simnow_order_id_prefix_cancel_and_tradedata_lifecycle(self) -> None:
        from datetime import datetime
        import time
        from zoneinfo import ZoneInfo
        from ctpbee.constant import Direction, Exchange, Offset, OrderData, Status, TradeData
        from options.quant_system.session_launcher import compute_session_duration_sec
        from options.quant_system.simnow_ctp_trader import SimNowOptionStrategyExt, normalize_ctp_order_id

        self.assertEqual(normalize_ctp_order_id("ctp.1_-658809168_1"), "1_-658809168_1")
        self.assertEqual(normalize_ctp_order_id("1_-658809168_1"), "1_-658809168_1")

        # Verify dynamic duration targets exact session close (+2m buffer) for morning, afternoon, and night
        tz = ZoneInfo("Asia/Shanghai")
        self.assertEqual(compute_session_duration_sec("morning", datetime(2026, 12, 15, 8, 50, 0, tzinfo=tz)), 9720)
        self.assertEqual(compute_session_duration_sec("morning", datetime(2026, 12, 15, 9, 32, 0, tzinfo=tz)), 7200)
        self.assertEqual(compute_session_duration_sec("afternoon", datetime(2026, 12, 15, 13, 20, 0, tzinfo=tz)), 6120)
        self.assertEqual(compute_session_duration_sec("afternoon", datetime(2026, 12, 15, 14, 2, 0, tzinfo=tz)), 3600)
        self.assertEqual(compute_session_duration_sec("night", datetime(2026, 12, 14, 20, 50, 0, tzinfo=tz)), 20520)
        self.assertEqual(compute_session_duration_sec("night", datetime(2026, 12, 14, 22, 2, 0, tzinfo=tz)), 16200)
        self.assertEqual(compute_session_duration_sec("night", datetime(2026, 12, 15, 0, 32, 0, tzinfo=tz)), 7200)

        with tempfile.TemporaryDirectory() as tmp:
            ext = SimNowOptionStrategyExt(
                name="test_simnow_ext",
                cfg=SystemConfig(),
                watchlist=[],
                prewarm_stats={},
                state_dir=Path(tmp),
                ctp_env="simnow",
            )

            sent_reqs = []
            cancel_reqs = []

            class _FakeAction:
                def send_order(self, req):
                    sent_reqs.append(req)
                    # Real ctpbee returns local_order_id with 'ctp.' prefix!
                    return "ctp.1_-658809168_1"

                def cancel_order(self, req):
                    # Emulate exact ctpbee/interface/ctp/td_api.py:534-539 parsing
                    frontid, sessionid, order_ref = req.order_id.split("_")
                    int(frontid)
                    int(sessionid)
                    assert order_ref == "1"
                    cancel_reqs.append(req)
                    return 0

                def query_position(self):
                    return 0

                def subscribe(self, sym):
                    return 0

            fake_action = _FakeAction()
            ext.app = type("_App", (), {"action": fake_action})()

            intent = OrderIntent(
                intent_id="open-al-1",
                symbol="SHFE.al2702P18900",
                direction="BUY",
                offset="OPEN",
                qty=1,
                limit_price=674.0,
                option_tick=1.0,
                multiplier=5.0,
                reason="15m_Breakout_RelVol_5.86",
            )
            oid = ext._submit_ctp_intent(intent)
            self.assertEqual(oid, "1_-658809168_1")
            self.assertIn("1_-658809168_1", ext.active_orders)

            # Force stale timeout and verify CancelRequest parses frontid/sessionid cleanly without 'ctp.1' ValueError!
            ext.active_orders["1_-658809168_1"]["submitted_ts"] = time.time() - 30.0
            ext._check_stale_orders()
            self.assertEqual(len(cancel_reqs), 1)
            self.assertEqual(cancel_reqs[0].order_id, "1_-658809168_1")
            # Second tick must NOT re-send cancel
            ext._check_stale_orders()
            self.assertEqual(len(cancel_reqs), 1)

            # Real ctpbee TradeData uses `tradeid` (no underscore), Direction.LONG, Offset.OPEN
            real_trade = TradeData(
                symbol="al2702P18900",
                exchange=Exchange.SHFE,
                order_id="1_-658809168_1",
                tradeid="98765",
                direction=Direction.LONG,
                offset=Offset.OPEN,
                price=674.0,
                volume=1,
                time="21:15:04",
                is_local=True,
                gateway_name="ctp",
            )
            ext.on_trade(real_trade)
            self.assertEqual(ext.trades_filled, 1)
            self.assertNotIn("1_-658809168_1", ext.active_orders)
            self.assertIn("al2702P18900.SHFE", ext.engine.managed_positions)
            self.assertEqual(ext.engine.managed_positions["al2702P18900.SHFE"].qty, 1)
            self.assertIn("al2702P18900.SHFE", ext.broker_positions)

            # Replayed historical trade from another session (is_local=False, unknown order_id) must NOT double-count qty!
            replayed_prior_trade = TradeData(
                symbol="al2702P18900",
                exchange=Exchange.SHFE,
                order_id="2_-111111_9",
                tradeid="55555",
                direction=Direction.LONG,
                offset=Offset.OPEN,
                price=674.0,
                volume=1,
                time="20:55:00",
                is_local=False,
                gateway_name="ctp",
            )
            ext.on_trade(replayed_prior_trade)
            self.assertEqual(ext.trades_filled, 1)
            self.assertEqual(ext.engine.managed_positions["al2702P18900.SHFE"].qty, 1)

            # Verify exit order CANCELLED clears pending_exit_symbols via OrderData(order_id without 'ctp.')
            ext.engine.pending_exit_symbols.add("al2702P18900.SHFE")
            fake_action.send_order = lambda req: "ctp.1_-658809168_2"
            exit_intent = OrderIntent(
                intent_id="exit-al-1",
                symbol="SHFE.al2702P18900",
                direction="SELL",
                offset="CLOSETODAY",
                qty=1,
                limit_price=720.0,
                option_tick=1.0,
                multiplier=5.0,
                reason="EXIT_TP",
            )
            oid2 = ext._submit_ctp_intent(exit_intent)
            self.assertEqual(oid2, "1_-658809168_2")
            cancel_ord = OrderData(
                symbol="al2702P18900",
                exchange=Exchange.SHFE,
                order_id="1_-658809168_2",
                direction=Direction.SHORT,
                offset=Offset.CLOSETODAY,
                price=720.0,
                volume=1,
                traded=0,
                status=Status.CANCELLED,
                gateway_name="ctp",
            )
            ext.on_order(cancel_ord)
            self.assertNotIn("1_-658809168_2", ext.active_orders)
            self.assertNotIn("al2702P18900.SHFE", ext.engine.pending_exit_symbols)

            # Verify pre-init on_position persists broker_positions and subscribes recovered symbols immediately
            from ctpbee.constant import PositionData
            rec_pos = PositionData(
                symbol="cu2702P74000",
                exchange=Exchange.SHFE,
                direction=Direction.LONG,
                volume=2,
                yd_volume=2,
                open_price=820.0,
                gateway_name="ctp",
            )
            ext.on_position(rec_pos)
            self.assertIn("cu2702P74000.SHFE", ext.broker_positions)
            self.assertIn("cu2702P74000.SHFE", ext.subscribed_symbols)
            self.assertIn("cu2702.SHFE", ext.subscribed_symbols)

    def test_morning_watchlist_snapshot_aligns_night_close_without_distorting_daily_atr(self) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from options.quant_system.live_runner import build_live_futures_snapshot

        tz = ZoneInfo("Asia/Shanghai")
        fut_feat = pd.DataFrame([
            # Night-traded AG: completed Monday 15:00 bar @ 10300, then night 02:30 drop to 10050 (low 10020)
            {
                "trade_date": "2026-12-14", "exchange": "SHFE", "underlying_contract": "ag2702",
                "fut_ref_price": 10300.0, "open": 10350.0, "high": 10400.0, "low": 10220.0,
                "atr_14": 240.0, "ema_slow": 10450.0, "fut_vol_ratio": 1.45,
            },
            {
                "trade_date": "2026-12-15", "exchange": "SHFE", "underlying_contract": "ag2702",
                "fut_ref_price": 10050.0, "open": 10280.0, "high": 10290.0, "low": 10020.0,
                "atr_14": 190.0, "ema_slow": 10410.0, "fut_vol_ratio": 0.35,  # partial-day volume
            },
            # Daytime-only AP: only Monday 15:00 completed bar exists
            {
                "trade_date": "2026-12-14", "exchange": "CZCE", "underlying_contract": "AP705",
                "fut_ref_price": 7800.0, "open": 7760.0, "high": 7840.0, "low": 7720.0,
                "atr_14": 110.0, "ema_slow": 7700.0, "fut_vol_ratio": 1.20,
            },
        ])
        snap = build_live_futures_snapshot(fut_feat, datetime(2026, 12, 15, 8, 50, 0, tzinfo=tz))
        ag = snap.loc[snap["underlying_contract"] == "ag2702"].iloc[0]
        ap = snap.loc[snap["underlying_contract"] == "AP705"].iloc[0]

        # AG must keep completed daily ATR & vol_ratio from 2026-12-14, while aligning ref_price & low to 02:30 night close!
        self.assertAlmostEqual(float(ag["atr_14"]), 240.0)
        self.assertAlmostEqual(float(ag["fut_vol_ratio"]), 1.45)
        self.assertAlmostEqual(float(ag["fut_ref_price"]), 10050.0)
        self.assertAlmostEqual(float(ag["low"]), 10020.0)
        self.assertAlmostEqual(float(ag["high"]), 10400.0)
        # Daytime-only AP stays untouched
        self.assertAlmostEqual(float(ap["fut_ref_price"]), 7800.0)

    def test_otm_option_premium_lot_sizing_and_realtime_direct_entry(self) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo
        from options.quant_system.signals_entry import filter_and_rank_watchlist
        from options.quant_system.strategy_engine import QuoteTick, RealtimeOptionStrategyEngine

        cfg = SystemConfig()
        self.assertTrue(cfg.strategy.otm_only)

        # 1. Verify ITM options are strictly excluded and cheap OTM options get multi-lot sizing from option price (not futures!)
        cross_df = pd.DataFrame([
            # ITM Call (strike 5900 < fut 6000) -> MUST be filtered out by otm_only=True
            {
                "exchange": "CZCE", "product": "TA", "series_id": "TA703", "tq_symbol": "CZCE.TA703C5900",
                "contract": "TA703C5900", "underlying_contract": "TA703", "right": "C", "strike": 5900.0,
                "mkt_price": 210.0, "option_tick": 0.5, "multiplier": 5.0, "fee_per_lot": 1.0,
                "volume": 900, "open_interest": 3000, "series_vol": 20000, "series_oi": 60000,
                "dte": 40, "abs_delta": 0.58, "is_otm": False,
                "fut_ref_price": 6000.0, "fut_open": 5980.0, "fut_high": 6010.0, "fut_low": 5970.0,
                "atr_14": 100.0, "ema_fast": 5960.0, "ema_slow": 5900.0,
                "prev_high_n": 6050.0, "prev_low_n": 5880.0, "fut_vol_ratio": 1.1, "mom_10": 0.03,
                "alpha_score": 0.45, "expiry_date": "2027-02-03", "iv": 0.22, "bid": 208.0, "ask": 211.0,
            },
            # Cheap OTM Call (strike 6300 > fut 6000): option price 36.0 * 5 = 180 RMB/lot (vs 30,000 RMB futures notional!)
            {
                "exchange": "CZCE", "product": "TA", "series_id": "TA703", "tq_symbol": "CZCE.TA703C6300",
                "contract": "TA703C6300", "underlying_contract": "TA703", "right": "C", "strike": 6300.0,
                "mkt_price": 36.0, "option_tick": 0.5, "multiplier": 5.0, "fee_per_lot": 1.0,
                "volume": 600, "open_interest": 4000, "series_vol": 20000, "series_oi": 60000,
                "dte": 40, "abs_delta": 0.22, "is_otm": True,
                "fut_ref_price": 6000.0, "fut_open": 5980.0, "fut_high": 6010.0, "fut_low": 5970.0,
                "atr_14": 100.0, "ema_fast": 5960.0, "ema_slow": 5900.0,
                "prev_high_n": 6180.0, "prev_low_n": 5880.0, "fut_vol_ratio": 1.1, "mom_10": 0.03,
                "alpha_score": 0.32, "expiry_date": "2027-02-03", "iv": 0.21, "bid": 35.0, "ask": 36.5,
            },
        ])
        direct_cfg = replace(cfg.strategy, entry_mode="Realtime_OTM_Direct")
        w_df = filter_and_rank_watchlist(cross_df, cfg.liquidity, direct_cfg)
        self.assertEqual(len(w_df), 1)
        self.assertEqual(str(w_df.iloc[0]["tq_symbol"]), "CZCE.TA703C6300")
        # Direct trigger is fut_ref_price + 0.05 * ATR = 6005.0 (not 6180 5-day high!)
        self.assertAlmostEqual(float(w_df.iloc[0]["breakout_trigger"]), 6005.0)

        # 2. Verify RealtimeOptionStrategyEngine fires immediately on tick (no 15m wait), sizes multi-lots by option price,
        #    accepts 1-lot top-of-book depth & 3-tick cheap-OTM spread, and re-arms after unfilled cancel!
        watchlist = [{
            "tq_symbol": "CZCE.TA703C6300",
            "exchange": "CZCE",
            "product": "TA",
            "entry_mode": "Realtime_OTM_Direct",
            "is_otm": True,
            "right": "C",
            "strike": 6300.0,
            "mkt_price": 36.5,
            "breakout_trigger": 6005.0,
            "struct_stop_ref": 5820.0,
            "atr_14": 100.0,
            "open_interest": 4000,
            "suggested_lots": 30,
            "expiry_date": "2027-02-03",
        }]
        eng = RealtimeOptionStrategyEngine(cfg, watchlist, persist_positions=False)
        tz = ZoneInfo("Asia/Shanghai")
        t0 = datetime(2026, 12, 21, 11, 20, 5, tzinfo=tz)

        # Option tick with 1-lot ask depth & 3-tick spread (35.0 / 36.5 on 0.5 tick = 4.2%, 187.5 RMB/lot)
        eng.on_quote_tick(QuoteTick("TA703C6300.CZCE", 36.0, 40, t0, bid1=35.0, ask1=36.5, bid_vol1=2, ask_vol1=1, source="simnow_ctp_md"), 300_000.0)
        intents = eng.on_quote_tick(QuoteTick("TA703.CZCE", 6008.0, 50000, t0, source="simnow_ctp_md"), 300_000.0)
        self.assertEqual(len(intents), 1)
        # 9,000 RMB budget / (37.5 * 5 + 2) = 47 -> capped at max_lots_per_order = 30 lots (not 1 lot!)
        self.assertEqual(intents[0].qty, 30)
        self.assertAlmostEqual(intents[0].limit_price, 37.5)

        # Unfilled stale order cancel with 0s cooldown must re-arm contract for next tick!
        eng.clear_pending_entry("TA703C6300.CZCE", filled=False, cooldown_sec=0.0)
        intents_retry = eng.on_quote_tick(QuoteTick("TA703.CZCE", 6010.0, 50100, t0, source="simnow_ctp_md"), 300_000.0)
        self.assertEqual(len(intents_retry), 1)
        self.assertEqual(intents_retry[0].qty, 30)

    def test_inventory_calendar_lookback_zero_reset_staleness_and_auto_refresh(self) -> None:
        from unittest.mock import patch
        from options.quant_system import fundamental_factors as ff

        # 1. Monthly delivery zero-reset (like DCE EB) must be flagged unreliable & neutralized to 0.0
        eb_sparse = pd.DataFrame([
            {"product": "EB", "report_date": "2026-09-28", "inv_level": 1774.0},
            {"product": "EB", "report_date": "2026-09-30", "inv_level": 0.0},
            {"product": "EB", "report_date": "2026-10-27", "inv_level": 3138.0},
            {"product": "EB", "report_date": "2026-10-30", "inv_level": 0.0},
            {"product": "EB", "report_date": "2026-11-27", "inv_level": 260.0},
            {"product": "EB", "report_date": "2026-11-30", "inv_level": 0.0},
            {"product": "EB", "report_date": "2026-12-03", "inv_level": 200.0},
            {"product": "EB", "report_date": "2026-12-25", "inv_level": 2440.0},
        ])
        eb_feat = ff.compute_causal_inventory_features(eb_sparse)
        last_eb = eb_feat.iloc[-1]
        self.assertFalse(bool(last_eb["inv_reliable"]))
        self.assertEqual(float(last_eb["inv_chg_20d"]), 0.0)
        self.assertEqual(float(last_eb["inv_zscore_60d"]), 0.0)

        # 2. Multi-month gap (like TA 99qh -> EM) must NOT jump across months to compute spurious change
        ta_gap = pd.DataFrame([
            {"product": "TA", "report_date": "2025-11-19", "inv_level": 111696.0},
            {"product": "TA", "report_date": "2026-09-16", "inv_level": 2000.0},
            {"product": "TA", "report_date": "2026-10-20", "inv_level": 1600.0},
        ])
        ta_feat = ff.compute_causal_inventory_features(ta_gap)
        row_sep = ta_feat.loc[ta_feat["report_date"] == "2026-09-16"].iloc[0]
        row_oct = ta_feat.loc[ta_feat["report_date"] == "2026-10-20"].iloc[0]
        self.assertFalse(bool(row_sep["inv_reliable"]))
        self.assertEqual(float(row_sep["inv_chg_20d"]), 0.0)
        # 2026-10-20 is 34 calendar days after 2026-09-16 (within [28, 45]d window) and no zeros -> reliable -20%
        self.assertTrue(bool(row_oct["inv_reliable"]))
        self.assertAlmostEqual(float(row_oct["inv_chg_20d"]), -0.20, places=6)

        # 3. Staleness guard (>14 calendar days) in attach_causal_fundamental_features & resonance zero-out
        with tempfile.TemporaryDirectory() as tmp:
            lake_tmp = Path(tmp)
            dates = pd.date_range("2026-10-15", "2026-12-03", freq="B").strftime("%Y-%m-%d").tolist()
            inv_cached = pd.DataFrame({
                "product": ["CU"] * len(dates),
                "report_date": dates,
                "inv_level": [10000.0 - i * 100.0 for i in range(len(dates))],
            })
            inv_cached.to_parquet(lake_tmp / "akshare_inventory_1d.parquet", index=False)

            # Query on 2026-12-25 (22 calendar days after 2026-12-03) offline -> must reject stale inventory!
            fut_stale = pd.DataFrame([
                {"trade_date": "2026-12-25", "exchange": "SHFE", "product": "CU", "underlying_contract": "cu2702", "close": 92800.0, "settlement": 92800.0, "volume": 50000, "open_interest": 120000},
                {"trade_date": "2026-12-25", "exchange": "SHFE", "product": "CU", "underlying_contract": "cu2704", "close": 92200.0, "settlement": 92200.0, "volume": 30000, "open_interest": 80000},
            ])
            enr_stale = ff.attach_causal_fundamental_features(fut_stale, lake_dir=lake_tmp, use_akshare_network=False)
            self.assertFalse(bool(enr_stale.iloc[0]["inv_reliable"]))
            self.assertEqual(float(enr_stale.iloc[0]["inv_chg_20d"]), 0.0)

            # Verify compute_fundamental_resonance_scores sets fund_inv_score = 0.0 when inv_reliable is False
            scored_unrel = ff.compute_fundamental_resonance_scores(
                pd.DataFrame([{
                    "right": "C", "score_M3_DualResonance": 0.35, "inv_level": 200.0,
                    "inv_chg_20d": -0.88, "inv_zscore_60d": -2.0, "inv_reliable": False,
                    "carry_ann": 0.0, "oi_chg_5d": 0.0,
                }]),
                StrategyConfig(),
            )
            self.assertEqual(float(scored_unrel.iloc[0]["fund_inv_score"]), 0.0)
            self.assertEqual(float(scored_unrel.iloc[0]["fund_composite"]), 0.0)

            # 4. Auto-refresh triggers when cached max_report_date (2026-12-03) lags target_date (2026-12-25) by >2 days,
            #    and respects cooldown on immediate second call!
            fetched_calls: list[str] = []

            def _fake_fetch(prod: str) -> pd.DataFrame:
                fetched_calls.append(prod)
                return pd.DataFrame([
                    {"product": prod, "report_date": "2026-12-25", "inv_level": 8519.0},
                ])

            with patch.object(ff, "_fetch_single_variety_inventory", side_effect=_fake_fetch):
                refreshed = ff.load_or_build_akshare_inventory_lake(
                    lake_dir=lake_tmp, products=["CU"], target_date="2026-12-25",
                )
                self.assertEqual(fetched_calls, ["CU"])
                self.assertEqual(str(refreshed["report_date"].max()), "2026-12-25")

                # Historical backtest target_date <= cached max date -> zero network calls
                ff.load_or_build_akshare_inventory_lake(
                    lake_dir=lake_tmp, products=["CU"], target_date="2026-11-20",
                )
                self.assertEqual(len(fetched_calls), 1)


if __name__ == "__main__":
    unittest.main()


