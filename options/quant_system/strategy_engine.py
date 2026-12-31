"""Platform-Agnostic Real-Time Option Strategy Runtime Engine.

Hexagonal Architecture (Zero Platform Lock-In):
- Core Engine (`RealtimeOptionStrategyEngine`) has ZERO imports of `tqsdk` or `ctpbee`.
- Accepts standardized `QuoteTick` and `FillEvent` objects from ANY market-data / broker adapter
  (`TqSdk` / `TqKq` / `TqBacktest` / `ctpbee SimNow` / `ctpbee Live` / `Paper`).
- Executes the exact same pipeline across all platforms:
  1. Symbol canonicalization across all 5 Chinese commodity exchanges (`SHFE`/`INE`/`DCE`/`CZCE`/`GFEX`)
  2. `Live15mBarAggregator` (cumulative tick -> closed 15-minute OHLCV bars + ORB high/low)
  3. `15m` Breakout + `RelVol >= 1.15x` + `1.2x ATR` anti-chase entry confirmation
  4. `compute_initial_order_lots` full-premium budget sizing
  5. `E_Composite` 6-rule exit state machine + `S2_ProfitPyramid` scaling (`evaluate_scaling_or_roll`)
  6. 8-Gate `PreTradeRiskFirewall` validation -> emits standardized `list[OrderIntent]`
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import DEFAULT_STATE_DIR, ExecutionConfig, SystemConfig, get_variety_spec
from .execution_gateway import OrderIntent, PreTradeRiskFirewall, round_to_tick
from .exit_manager import evaluate_exit_decision
from .position_scaling import OptionPosition, compute_initial_order_lots, evaluate_scaling_or_roll
from .symbol_mapper import parse_option_symbol, to_ctpbee_symbol


SH_TZ = ZoneInfo("Asia/Shanghai")


def clean_market_price(val: Any) -> float:
    """Sanitize market prices, rejecting NaN, <=0, and CTP DBL_MAX (~1.79e308) sentinels."""
    try:
        f = float(val or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return f if (0.0 < f < 1e12 and math.isfinite(f)) else 0.0


def canonicalize_instrument_symbol(raw_symbol: str) -> str:
    """Convert any TqSdk ('SHFE.al2701P20600'), ctpbee ('al2701P20600.SHFE'), or '.ctp' symbol to canonical '<code_native>.<EXCHANGE>'."""
    if not raw_symbol:
        return ""
    try:
        return to_ctpbee_symbol(raw_symbol)
    except ValueError:
        return raw_symbol.strip()


@dataclass(frozen=True)
class QuoteTick:
    """Platform-neutral Level-1 market quote snapshot."""
    symbol: str
    last_price: float
    volume: int = 0
    dt: Optional[datetime] = None
    bid1: float = 0.0
    ask1: float = 0.0
    bid_vol1: int = 0
    ask_vol1: int = 0
    upper_limit: float = 0.0
    lower_limit: float = 0.0
    source: str = "live"


@dataclass(frozen=True)
class FillEvent:
    """Platform-neutral order fill notification."""
    symbol: str
    direction: str             # 'BUY' | 'SELL'
    offset: str                # 'OPEN' | 'CLOSE' | 'CLOSETODAY'
    price: float
    qty: int
    trade_id: str = ""
    dt: Optional[datetime] = None


class Live15mBarAggregator:
    """Aggregates cumulative exchange Tick/Quote snapshots into closed 15-minute OHLCV bars."""

    def __init__(self, initial_mean_vol: float = 500.0, orb_high: float = 0.0, orb_low: float = 0.0) -> None:
        self.cur_bucket: Optional[str] = None
        self.open: float = 0.0
        self.high: float = 0.0
        self.low: float = 0.0
        self.close: float = 0.0
        self.prev_cum_vol: Optional[int] = None
        self.bar_vol: int = 0
        self.closed_bars: list[dict[str, Any]] = []
        self.initial_mean_vol = max(initial_mean_vol, 1.0)
        self.orb_high = orb_high
        self.orb_low = orb_low

    @staticmethod
    def _bucket_key(dt: datetime) -> str:
        minute_floor = (dt.minute // 15) * 15
        return dt.strftime(f"%Y-%m-%d %H:{minute_floor:02d}:00")

    def on_tick(self, price: float, cum_volume: int, dt: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """Update current 15m bar; returns the just-closed bar dict whenever a 15m boundary rolls over."""
        if price <= 0 or price >= 1e12 or not math.isfinite(price):
            return None
        now = dt or datetime.now(SH_TZ)
        bkey = self._bucket_key(now)

        if self.prev_cum_vol is None or cum_volume < self.prev_cum_vol:
            vol_delta = 0
        else:
            vol_delta = cum_volume - self.prev_cum_vol
        self.prev_cum_vol = cum_volume

        closed_bar = None
        if self.cur_bucket is None:
            self.cur_bucket = bkey
            self.open = self.high = self.low = self.close = price
            self.bar_vol = vol_delta
        elif bkey != self.cur_bucket:
            closed_bar = {
                "bar_dt": self.cur_bucket,
                "open": self.open,
                "high": self.high,
                "low": self.low,
                "close": self.close,
                "volume": self.bar_vol,
            }
            self.closed_bars.append(closed_bar)
            if len(self.closed_bars) > 60:
                self.closed_bars = self.closed_bars[-60:]
            self.cur_bucket = bkey
            self.open = self.high = self.low = self.close = price
            self.bar_vol = vol_delta
        else:
            self.high = max(self.high, price)
            self.low = min(self.low, price)
            self.close = price
            self.bar_vol += vol_delta

        return closed_bar

    def mean_15m_volume(self) -> float:
        prior = [b["volume"] for b in self.closed_bars[:-1] if b["volume"] > 0]
        if not prior:
            return self.initial_mean_vol
        return float(np.mean(prior + [self.initial_mean_vol]))


class RealtimeOptionStrategyEngine:
    """Single unified real-time option strategy kernel shared by TqSdk, ctpbee, and Paper adapters."""

    def __init__(
        self,
        cfg: SystemConfig,
        watchlist: list[dict],
        exec_cfg: Optional[ExecutionConfig] = None,
        prewarm_stats: Optional[dict[str, Any]] = None,
        state_dir: Path = DEFAULT_STATE_DIR,
        persist_positions: bool = True,
    ) -> None:
        self.cfg = cfg
        self.state_dir = state_dir
        self.persist_positions = persist_positions
        if self.persist_positions:
            self.state_dir.mkdir(parents=True, exist_ok=True)

        self.exec_cfg = exec_cfg or cfg.execution
        self.firewall = PreTradeRiskFirewall(cfg.risk, cfg.liquidity, self.exec_cfg)

        self.watch_by_opt: dict[str, dict] = {}
        self.opts_by_und: dict[str, list[str]] = {}
        self.subscribe_targets: set[str] = set()
        self.aggregators: dict[str, Live15mBarAggregator] = {}

        bar_stats = (prewarm_stats or {}).get("bars", prewarm_stats or {})
        seed_quotes = (prewarm_stats or {}).get("seed_quotes", {})

        for w in watchlist:
            po = parse_option_symbol(w.get("tq_symbol") or w.get("ctpbee_symbol") or "")
            if not po:
                continue
            opt_sym = po.ctpbee_symbol
            und_sym = po.ctpbee_underlying
            self.watch_by_opt[opt_sym] = {**w, "ctpbee_underlying": und_sym, "tq_symbol": po.tq_symbol}
            self.opts_by_und.setdefault(und_sym, []).append(opt_sym)
            self.subscribe_targets.add(opt_sym)
            self.subscribe_targets.add(und_sym)
            pw = bar_stats.get(und_sym, {}) if isinstance(bar_stats, dict) else {}
            self.aggregators.setdefault(
                und_sym,
                Live15mBarAggregator(
                    initial_mean_vol=float(pw.get("mean_vol", 500.0)),
                    orb_high=float(pw.get("orb_high", 0.0)),
                    orb_low=float(pw.get("orb_low", 0.0)),
                ),
            )

        self.latest_ticks: dict[str, dict[str, Any]] = dict(seed_quotes) if isinstance(seed_quotes, dict) else {}
        self.managed_positions: dict[str, OptionPosition] = {}
        self.yd_long_positions: dict[str, int] = {}
        self.triggered_entries: set[str] = set()
        self.pending_entry_symbols: set[str] = set()
        self.entry_cooldown_until: dict[str, float] = {}
        self.pending_exit_symbols: set[str] = set()
        self.events_log: list[dict[str, Any]] = []
        self._skip_event_ts: dict[str, float] = {}
        self._intent_seq: int = 0

        if self.persist_positions:
            self._load_persisted_positions()

    def _next_intent_id(self, prefix: str, sym: str) -> str:
        self._intent_seq += 1
        return f"{prefix}-{sym}-{int(time.time())}-{self._intent_seq}"

    def sync_broker_long_position(
        self,
        raw_symbol: str,
        total_vol: int,
        yd_vol: int = 0,
        avg_price: float = 0.0,
    ) -> None:
        sym = canonicalize_instrument_symbol(raw_symbol)
        if total_vol > 0:
            self.yd_long_positions[sym] = max(0, int(yd_vol))
            self.subscribe_targets.add(sym)
            po = parse_option_symbol(sym)
            if po:
                self.subscribe_targets.add(po.ctpbee_underlying)
                if sym not in self.managed_positions and avg_price > 0:
                    spec = get_variety_spec(po.product, po.exchange)
                    opt_q = self.latest_ticks.get(sym, {})
                    ref_mkt = float(opt_q.get("last_price") or 0.0)
                    unit_px = avg_price
                    if spec.multiplier > 1 and ref_mkt > 0 and avg_price > ref_mkt * spec.multiplier * 0.4:
                        unit_px = avg_price / spec.multiplier
                    w = self.watch_by_opt.get(sym, {})
                    f_px = float(
                        self.latest_ticks.get(po.ctpbee_underlying, {}).get("last_price")
                        or w.get("breakout_trigger")
                        or po.strike
                    )
                    stop_ref = float(w.get("struct_stop_ref") or (f_px * (0.97 if po.right == "C" else 1.03)))
                    atr_v = max(abs(f_px - stop_ref) / max(self.cfg.strategy.underlying_atr_stop, 1.0), spec.future_tick * 10)
                    now_sh = datetime.now(SH_TZ)
                    self.managed_positions[sym] = OptionPosition(
                        position_id=int(now_sh.timestamp()),
                        exchange=po.exchange,
                        product=po.product.upper(),
                        underlying_contract=po.underlying_contract,
                        series_id=po.series_id,
                        contract=po.native_contract,
                        tq_symbol=po.tq_symbol,
                        right=po.right,
                        strike=po.strike,
                        expiry_date=str(w.get("expiry_date") or "2026-12-25"),
                        multiplier=spec.multiplier,
                        option_tick=spec.option_tick,
                        fee_per_lot=spec.fee_per_lot,
                        entry_date=now_sh.strftime("%Y-%m-%d"),
                        entry_bar_dt=now_sh.strftime("%Y-%m-%d %H:%M:%S"),
                        qty=int(total_vol),
                        initial_qty=int(total_vol),
                        reserved_qty=max(1, int(round(total_vol * 0.5))),
                        avg_entry_price=unit_px,
                        total_cost_rmb=unit_px * spec.multiplier * int(total_vol),
                        cum_fees_rmb=spec.fee_per_lot * int(total_vol),
                        entry_fut_price=f_px,
                        best_fut_price=f_px,
                        entry_atr=atr_v,
                        struct_stop=stop_ref,
                        entry_iv=float(w.get("iv") or 0.0),
                        entry_alpha_score=float(w.get("alpha_score") or 0.0),
                        peak_opt_price=max(unit_px, ref_mkt),
                    )
                    if self.persist_positions:
                        self._save_persisted_positions()
        else:
            self.yd_long_positions.pop(sym, None)

    def clear_pending_exit(self, raw_symbol: str) -> None:
        self.pending_exit_symbols.discard(canonicalize_instrument_symbol(raw_symbol))

    def clear_pending_entry(self, raw_symbol: str, filled: bool = False, cooldown_sec: Optional[float] = None) -> None:
        """Release a working entry lock; if unfilled (cancelled/rejected), re-arm after cooldown instead of locking all day."""
        sym = canonicalize_instrument_symbol(raw_symbol)
        self.pending_entry_symbols.discard(sym)
        if not filled and sym not in self.managed_positions:
            self.triggered_entries.discard(sym)
            cd = self.exec_cfg.entry_retry_cooldown_sec if cooldown_sec is None else cooldown_sec
            self.entry_cooldown_until[sym] = time.time() + max(0.0, float(cd))

    def _record_throttled_event(self, event: str, symbol: str, throttle_sec: float = 120.0, **extra: Any) -> None:
        key = f"{event}:{symbol}"
        now = time.time()
        if now - self._skip_event_ts.get(key, 0.0) >= throttle_sec:
            self._skip_event_ts[key] = now
            self.events_log.append({"event": event, "symbol": symbol, **extra})

    def on_quote_tick(
        self,
        tick: QuoteTick,
        effective_equity: float,
        daily_pnl_rmb: float = 0.0,
    ) -> list[OrderIntent]:
        """Process a normalized market tick from ANY platform and return 0+ validated OrderIntents."""
        sym = canonicalize_instrument_symbol(tick.symbol)
        if not sym:
            return []

        last_px = clean_market_price(tick.last_price)
        bid1 = clean_market_price(tick.bid1)
        ask1 = clean_market_price(tick.ask1)
        ts_dt = tick.dt or datetime.now(SH_TZ)

        self.latest_ticks[sym] = {
            "dt": ts_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "last_price": last_px,
            "bid1": bid1,
            "ask1": ask1,
            "bid_vol1": max(0, int(tick.bid_vol1 or 0)),
            "ask_vol1": max(0, int(tick.ask_vol1 or 0)),
            "upper_limit": clean_market_price(tick.upper_limit),
            "lower_limit": clean_market_price(tick.lower_limit),
            "volume": max(0, int(tick.volume or 0)),
            "source": tick.source,
        }

        intents: list[OrderIntent] = []

        # 1A. Real-time tick-level OTM direct entry (reacts immediately on option or underlying ticks without 15m close delay)
        if (sym in self.watch_by_opt or sym in self.opts_by_und) and last_px > 0:
            intents.extend(self._evaluate_realtime_direct_entries(sym, effective_equity, daily_pnl_rmb))

        # 1B. Underlying futures 15m bar aggregation -> Intraday_Breakout entry & S2 Pyramid scaling evaluation
        if sym in self.aggregators and last_px > 0:
            closed_bar = self.aggregators[sym].on_tick(last_px, max(0, int(tick.volume or 0)), ts_dt)
            if closed_bar is not None:
                intents.extend(self._evaluate_15m_entries(sym, closed_bar, effective_equity, daily_pnl_rmb))
                intents.extend(self._evaluate_15m_pyramid_scaling(sym, closed_bar, effective_equity, daily_pnl_rmb, ts_dt))

        # 2. Open option position real-time E_Composite exit check
        if sym in self.managed_positions and sym not in self.pending_exit_symbols:
            exit_intent = self._evaluate_open_position_exit(sym, effective_equity, daily_pnl_rmb, ts_dt)
            if exit_intent is not None:
                intents.append(exit_intent)

        return intents

    def _build_option_entry_intent(
        self,
        opt_sym: str,
        reason: str,
        effective_equity: float,
        daily_pnl_rmb: float,
        allow_single_sided_live_book: bool = False,
    ) -> Optional[OrderIntent]:
        """Size and firewall-validate an option BUY OPEN limit order strictly from per-lot option premium cost."""
        if (
            opt_sym in self.triggered_entries
            or opt_sym in self.pending_entry_symbols
            or opt_sym in self.managed_positions
            or time.time() < self.entry_cooldown_until.get(opt_sym, 0.0)
        ):
            return None
        if len(self.managed_positions) + len(self.pending_entry_symbols) >= self.cfg.risk.max_concurrent_positions:
            return None

        w = self.watch_by_opt[opt_sym]
        po = parse_option_symbol(opt_sym)
        spec = get_variety_spec(po.product if po else w["product"], w["exchange"])
        oq = self.latest_ticks.get(opt_sym)
        if not oq:
            self._record_throttled_event("ENTRY_SKIPPED_NO_OPTION_BOOK", opt_sym)
            return None

        bid1 = float(oq.get("bid1") or 0.0)
        ask1 = float(oq.get("ask1") or 0.0)
        last_px = float(oq.get("last_price") or 0.0)
        src = str(oq.get("source") or "")

        if ask1 > 0 and bid1 > 0 and ask1 > bid1:
            eff_bid = bid1
            eff_ask = ask1
            eff_ask_size = int(oq.get("ask_vol1") or 0) or None
        elif allow_single_sided_live_book and src != "tq_live_seed" and (ask1 > 0 or last_px > 0):
            base_px = ask1 if ask1 > 0 else max(last_px, bid1)
            eff_ask = round_to_tick(base_px + (0.0 if ask1 > 0 else spec.option_tick), spec.option_tick)
            eff_bid = bid1 if (0 < bid1 < eff_ask) else max(
                spec.option_tick,
                round_to_tick(eff_ask - spec.option_tick, spec.option_tick),
            )
            if eff_ask <= eff_bid:
                eff_ask = round_to_tick(eff_bid + spec.option_tick, spec.option_tick)
            eff_ask_size = max(1, int(oq.get("ask_vol1") or 1))
        else:
            self._record_throttled_event("ENTRY_SKIPPED_NO_OPTION_BOOK", opt_sym, bid1=bid1, ask1=ask1, source=src)
            return None

        # Option-price anti-chase guard against watchlist reference option price
        ref_opt_px = float(w.get("mkt_price") or 0.0)
        max_opt_chase = float(getattr(self.cfg.strategy, "max_option_chase_ratio", 1.35) or 1.35)
        if ref_opt_px > 0 and eff_ask > ref_opt_px * max_opt_chase:
            self._record_throttled_event("ENTRY_SKIPPED_OPTION_CHASE", opt_sym, ask=eff_ask, ref_opt_px=ref_opt_px)
            return None

        lim_px = round_to_tick(
            eff_ask + self.exec_cfg.limit_slippage_ticks * spec.option_tick,
            spec.option_tick,
        )
        up_lim = float(oq.get("upper_limit") or 0.0)
        if up_lim > 2 * spec.option_tick:
            lim_px = min(lim_px, round_to_tick(up_lim - spec.option_tick, spec.option_tick))

        open_und_cost = sum(
            p.total_cost_rmb for p in self.managed_positions.values() if p.product == spec.product.upper()
        )
        open_port_cost = sum(p.total_cost_rmb for p in self.managed_positions.values())
        eff_avail_vol = max(int(oq.get("volume") or 0), int(float(w.get("open_interest") or 0) * 0.35), 200)

        qty, _ = compute_initial_order_lots(
            equity=effective_equity,
            cash=effective_equity - open_port_cost,
            entry_fill_price=lim_px,
            multiplier=spec.multiplier,
            fee_per_lot=spec.fee_per_lot,
            avail_volume=eff_avail_vol,
            open_underlying_cost=open_und_cost,
            open_portfolio_cost=open_port_cost,
            risk_cfg=self.cfg.risk,
            liq_cfg=self.cfg.liquidity,
            strat_cfg=self.cfg.strategy,
        )
        if qty <= 0:
            self._record_throttled_event("ENTRY_BLOCKED_BUDGET_ZERO_LOTS", opt_sym, limit_price=lim_px, multiplier=spec.multiplier)
            return None

        intent = OrderIntent(
            intent_id=self._next_intent_id("open", opt_sym),
            symbol=opt_sym,
            direction="BUY",
            offset="OPEN",
            qty=qty,
            limit_price=lim_px,
            option_tick=spec.option_tick,
            multiplier=spec.multiplier,
            fee_per_lot=spec.fee_per_lot,
            bid=eff_bid,
            ask=eff_ask,
            bid_size=int(oq.get("bid_vol1") or 0) or None,
            ask_size=eff_ask_size,
            lower_limit=oq["lower_limit"] if oq["lower_limit"] > 0 else None,
            upper_limit=up_lim if up_lim > 0 else None,
            reason=reason,
        )
        ok, reasons = self.firewall.check(intent, effective_equity, daily_pnl_rmb, open_und_cost, open_port_cost)
        if not ok:
            self._record_throttled_event("ENTRY_REJECTED_FIREWALL", opt_sym, reasons=reasons, limit_price=lim_px, qty=qty)
            return None

        self.triggered_entries.add(opt_sym)
        self.pending_entry_symbols.add(opt_sym)
        return intent

    def _evaluate_realtime_direct_entries(
        self,
        trigger_sym: str,
        effective_equity: float,
        daily_pnl_rmb: float,
    ) -> list[OrderIntent]:
        """Immediate tick-level entry evaluation for cheap OTM options in `Realtime_OTM_Direct` mode."""
        cand_opts = [trigger_sym] if trigger_sym in self.watch_by_opt else list(self.opts_by_und.get(trigger_sym, []))
        out: list[OrderIntent] = []
        for opt_sym in cand_opts:
            w = self.watch_by_opt.get(opt_sym)
            if not w:
                continue
            mode = str(w.get("entry_mode") or self.cfg.strategy.entry_mode)
            if mode != "Realtime_OTM_Direct":
                continue

            oq = self.latest_ticks.get(opt_sym)
            # In live SimNow adapter, wait for actual live option market data rather than stale pre-market seed
            if not oq or (self.exec_cfg.gateway_type == "ctpbee" and oq.get("source") == "tq_live_seed"):
                continue

            und_sym = w["ctpbee_underlying"]
            uq = self.latest_ticks.get(und_sym)
            f_px = float((uq or {}).get("last_price") or 0.0)
            if f_px <= 0:
                continue

            right = str(w["right"])
            trig = float(w["breakout_trigger"])
            po = parse_option_symbol(opt_sym)
            spec = get_variety_spec(po.product if po else w["product"], w["exchange"])
            atr_est = float(w.get("atr_14") or 0.0) or max(
                abs(float(w["struct_stop_ref"]) - f_px) / max(self.cfg.strategy.underlying_atr_stop, 1.0),
                spec.future_tick * 10,
            )

            # Enforce true OTM status at live trigger time so we only buy cheap OTM options
            if po and self.cfg.strategy.otm_only:
                is_live_otm = (po.strike > f_px) if right == "C" else (po.strike < f_px)
                if not is_live_otm:
                    continue

            if right == "C":
                dir_ready = (f_px >= trig) and ((f_px - trig) <= self.cfg.strategy.max_chase_atr * atr_est)
            else:
                dir_ready = (f_px <= trig) and ((trig - f_px) <= self.cfg.strategy.max_chase_atr * atr_est)

            if not dir_ready:
                continue

            intent = self._build_option_entry_intent(
                opt_sym=opt_sym,
                reason=f"OTM_Direct_Fut_{f_px:.2f}",
                effective_equity=effective_equity,
                daily_pnl_rmb=daily_pnl_rmb,
                allow_single_sided_live_book=True,
            )
            if intent is not None:
                out.append(intent)
        return out

    def _evaluate_15m_entries(
        self,
        und_sym: str,
        closed_bar: dict[str, Any],
        effective_equity: float,
        daily_pnl_rmb: float,
    ) -> list[OrderIntent]:
        out: list[OrderIntent] = []
        agg = self.aggregators[und_sym]
        rel_vol = float(closed_bar["volume"]) / max(agg.mean_15m_volume(), 1.0)
        f_close = float(closed_bar["close"])

        for opt_sym in self.opts_by_und.get(und_sym, []):
            w = self.watch_by_opt[opt_sym]
            if str(w.get("entry_mode") or self.cfg.strategy.entry_mode) == "Realtime_OTM_Direct":
                continue
            if opt_sym in self.triggered_entries or opt_sym in self.managed_positions:
                continue
            right = str(w["right"])
            trig = float(w["breakout_trigger"])
            if agg.orb_high > 0 and right == "C":
                trig = max(trig, agg.orb_high)
            elif agg.orb_low > 0 and right == "P":
                trig = min(trig, agg.orb_low)

            po = parse_option_symbol(opt_sym)
            spec = get_variety_spec(po.product if po else w["product"], w["exchange"])
            atr_est = float(w.get("atr_14") or 0.0) or max(
                abs(float(w["struct_stop_ref"]) - f_close) / max(self.cfg.strategy.underlying_atr_stop, 1.0),
                spec.future_tick * 10,
            )

            if right == "C":
                is_brk = (f_close > trig) and ((f_close - trig) <= self.cfg.strategy.max_chase_atr * atr_est)
            else:
                is_brk = (f_close < trig) and ((trig - f_close) <= self.cfg.strategy.max_chase_atr * atr_est)

            if not (is_brk and rel_vol >= self.cfg.strategy.min_volume_ratio):
                continue

            intent = self._build_option_entry_intent(
                opt_sym=opt_sym,
                reason=f"15m_Breakout_RelVol_{rel_vol:.2f}",
                effective_equity=effective_equity,
                daily_pnl_rmb=daily_pnl_rmb,
                allow_single_sided_live_book=False,
            )
            if intent is not None:
                out.append(intent)
        return out

    def _evaluate_15m_pyramid_scaling(
        self,
        und_sym: str,
        closed_bar: dict[str, Any],
        effective_equity: float,
        daily_pnl_rmb: float,
        now_dt: datetime,
    ) -> list[OrderIntent]:
        out: list[OrderIntent] = []
        f_close = float(closed_bar["close"])
        for opt_sym, pos in list(self.managed_positions.items()):
            po = parse_option_symbol(opt_sym)
            if not po or po.ctpbee_underlying != und_sym:
                continue
            oq = self.latest_ticks.get(opt_sym)
            if not oq or oq["ask1"] <= 0 or oq["bid1"] <= 0:
                continue
            dte = max(0, (pd.to_datetime(pos.expiry_date) - pd.Timestamp(now_dt.date())).days)
            opt_row = pd.Series({
                "close": oq["last_price"] or oq["ask1"],
                "settlement": oq["bid1"],
                "volume": max(int(oq["volume"]), 100),
                "dte": dte,
            })
            fut_row = pd.Series({"close": f_close, "settlement": f_close, "atr_14": pos.entry_atr})
            open_und_cost = sum(p.total_cost_rmb for p in self.managed_positions.values() if p.product == pos.product)
            open_port_cost = sum(p.total_cost_rmb for p in self.managed_positions.values())

            act = evaluate_scaling_or_roll(
                pos=pos,
                opt_row=opt_row,
                fut_row=fut_row,
                day_chain=None,
                equity=effective_equity,
                cash=effective_equity - open_port_cost,
                open_underlying_cost=open_und_cost,
                open_portfolio_cost=open_port_cost,
                risk_cfg=self.cfg.risk,
                liq_cfg=self.cfg.liquidity,
                strat_cfg=self.cfg.strategy,
                slippage_ticks=self.exec_cfg.limit_slippage_ticks,
            )
            if act and act.get("action") == "SCALE_IN":
                add_qty = int(act["add_qty"])
                lim_px = round_to_tick(oq["ask1"] + self.exec_cfg.limit_slippage_ticks * pos.option_tick, pos.option_tick)
                intent = OrderIntent(
                    intent_id=self._next_intent_id("scale", opt_sym),
                    symbol=opt_sym,
                    direction="BUY",
                    offset="OPEN",
                    qty=add_qty,
                    limit_price=lim_px,
                    option_tick=pos.option_tick,
                    multiplier=pos.multiplier,
                    fee_per_lot=pos.fee_per_lot,
                    bid=oq["bid1"],
                    ask=oq["ask1"],
                    bid_size=oq["bid_vol1"] or None,
                    ask_size=oq["ask_vol1"] or None,
                    reason=str(act["reason"]),
                )
                ok, _ = self.firewall.check(intent, effective_equity, daily_pnl_rmb, open_und_cost, open_port_cost)
                if ok:
                    out.append(intent)
            # Update best_fut_price after scaling evaluation (prevents S2 order-of-mutation masking!)
            if pos.right == "C":
                pos.best_fut_price = max(pos.best_fut_price, f_close)
            else:
                pos.best_fut_price = min(pos.best_fut_price, f_close)
        return out

    def _evaluate_open_position_exit(
        self,
        opt_sym: str,
        effective_equity: float,
        daily_pnl_rmb: float,
        now_dt: datetime,
    ) -> Optional[OrderIntent]:
        pos = self.managed_positions.get(opt_sym)
        if pos is None:
            return None
        oq = self.latest_ticks.get(opt_sym)
        po = parse_option_symbol(opt_sym)
        if not oq or not po or oq["bid1"] <= 0:
            return None
        uq = self.latest_ticks.get(po.ctpbee_underlying)
        fut_px = float(uq["last_price"]) if uq and uq["last_price"] > 0 else pos.best_fut_price
        dte = max(0, (pd.to_datetime(pos.expiry_date) - pd.Timestamp(now_dt.date())).days)

        prev_best_fut = pos.best_fut_price
        opt_row = pd.Series({"close": oq["last_price"] or oq["bid1"], "settlement": oq["bid1"], "dte": dte})
        fut_row = pd.Series({"close": fut_px, "settlement": fut_px, "atr_14": pos.entry_atr})
        dec = evaluate_exit_decision(pos, opt_row, fut_row, self.cfg.strategy)
        if dec is None:
            # Preserve prev_best_fut until 15m bar close so S2 pyramid scaling sees new futures highs cleanly
            pos.best_fut_price = prev_best_fut
            return None

        yd_vol = self.yd_long_positions.get(opt_sym, 0)
        sell_qty = min(int(dec["sell_qty"]), pos.qty)
        offset_str = "CLOSETODAY" if (po.exchange in ("SHFE", "INE") and yd_vol < sell_qty) else "CLOSE"
        sell_px = max(
            pos.option_tick,
            round_to_tick(oq["bid1"] - self.exec_cfg.limit_slippage_ticks * pos.option_tick, pos.option_tick),
        )
        intent = OrderIntent(
            intent_id=self._next_intent_id("exit", opt_sym),
            symbol=opt_sym,
            direction="SELL",
            offset=offset_str,
            qty=sell_qty,
            limit_price=sell_px,
            option_tick=pos.option_tick,
            multiplier=pos.multiplier,
            fee_per_lot=pos.fee_per_lot,
            reason=str(dec["reason"]),
        )
        ok, _ = self.firewall.check(intent, effective_equity, daily_pnl_rmb, 0.0, 0.0)
        if not ok:
            return None
        self.pending_exit_symbols.add(opt_sym)
        return intent

    def on_fill(self, fill: FillEvent) -> Optional[OptionPosition]:
        """Update managed OptionPosition ledger from ANY platform's fill event."""
        sym = canonicalize_instrument_symbol(fill.symbol)
        po = parse_option_symbol(sym)
        if not po or fill.qty <= 0 or fill.price <= 0:
            return None

        now_dt = fill.dt or datetime.now(SH_TZ)
        is_buy = fill.direction.upper() in ("BUY", "LONG")
        is_open = "OPEN" in fill.offset.upper()

        if is_buy and is_open:
            self.pending_entry_symbols.discard(sym)
            self.triggered_entries.add(sym)
            spec = get_variety_spec(po.product, po.exchange)
            w = self.watch_by_opt.get(sym, {})
            f_px = float(
                self.latest_ticks.get(po.ctpbee_underlying, {}).get("last_price")
                or w.get("breakout_trigger")
                or po.strike
            )
            stop_ref = float(w.get("struct_stop_ref") or (f_px * (0.97 if po.right == "C" else 1.03)))
            atr_v = max(
                abs(f_px - stop_ref) / max(self.cfg.strategy.underlying_atr_stop, 1.0),
                spec.future_tick * 10,
            )
            exp_dt = str(w.get("expiry_date") or "2026-12-25")
            if sym in self.managed_positions:
                p = self.managed_positions[sym]
                tot_q = p.qty + fill.qty
                p.avg_entry_price = (p.avg_entry_price * p.qty + fill.price * fill.qty) / tot_q
                p.qty = tot_q
                p.total_cost_rmb = p.avg_entry_price * p.multiplier * p.qty
                p.cum_fees_rmb += spec.fee_per_lot * fill.qty
                p.scale_count += 1
            else:
                self.managed_positions[sym] = OptionPosition(
                    position_id=int(now_dt.timestamp()),
                    exchange=po.exchange,
                    product=po.product.upper(),
                    underlying_contract=po.underlying_contract,
                    series_id=po.series_id,
                    contract=po.native_contract,
                    tq_symbol=po.tq_symbol,
                    right=po.right,
                    strike=po.strike,
                    expiry_date=exp_dt,
                    multiplier=spec.multiplier,
                    option_tick=spec.option_tick,
                    fee_per_lot=spec.fee_per_lot,
                    entry_date=now_dt.strftime("%Y-%m-%d"),
                    entry_bar_dt=now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    qty=fill.qty,
                    initial_qty=fill.qty,
                    reserved_qty=max(1, int(round(fill.qty * 0.5))),
                    avg_entry_price=fill.price,
                    total_cost_rmb=fill.price * spec.multiplier * fill.qty,
                    cum_fees_rmb=spec.fee_per_lot * fill.qty,
                    entry_fut_price=f_px,
                    best_fut_price=f_px,
                    entry_atr=atr_v,
                    struct_stop=stop_ref,
                    entry_iv=float(w.get("iv") or 0.0),
                    entry_alpha_score=float(w.get("alpha_score") or 0.0),
                    peak_opt_price=fill.price,
                )
            if self.persist_positions:
                self._save_persisted_positions()
            return self.managed_positions[sym]

        if not is_buy and sym in self.managed_positions:
            self.pending_exit_symbols.discard(sym)
            p = self.managed_positions[sym]
            p.qty -= fill.qty
            if p.qty <= 0:
                self.managed_positions.pop(sym, None)
            else:
                p.tp1_done = True
                p.total_cost_rmb = p.avg_entry_price * p.multiplier * p.qty
            if self.persist_positions:
                self._save_persisted_positions()
            return self.managed_positions.get(sym)

        return None

    def watchlist_status_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for opt_sym, w in self.watch_by_opt.items():
            po = parse_option_symbol(opt_sym)
            spec = get_variety_spec(po.product if po else w.get("product", ""), w.get("exchange", ""))
            und_last = self.latest_ticks.get(w["ctpbee_underlying"], {}).get("last_price")
            opt_q = self.latest_ticks.get(opt_sym, {})
            opt_ask = opt_q.get("ask1")
            opt_last = opt_q.get("last_price")
            live_ref_px = float(opt_ask or opt_last or w.get("mkt_price") or 0.0)
            unit_cost = round(live_ref_px * spec.multiplier + 2.0 * spec.fee_per_lot, 2) if live_ref_px > 0 else w.get("unit_option_cost_rmb")
            rows.append({
                "ctpbee_symbol": opt_sym,
                "tq_symbol": w["tq_symbol"],
                "underlying": w["ctpbee_underlying"],
                "entry_mode": w.get("entry_mode", self.cfg.strategy.entry_mode),
                "right": w["right"],
                "strike": po.strike if po else w.get("strike"),
                "is_otm": (
                    (po.strike > float(und_last)) if (po and und_last and w["right"] == "C")
                    else ((po.strike < float(und_last)) if (po and und_last and w["right"] == "P") else bool(w.get("is_otm", True)))
                ),
                "breakout_trigger": w["breakout_trigger"],
                "struct_stop_ref": w["struct_stop_ref"],
                "unit_option_cost_rmb": unit_cost,
                "suggested_lots": w["suggested_lots"],
                "underlying_last": und_last,
                "option_last": opt_last,
                "option_bid1": opt_q.get("bid1"),
                "option_ask1": opt_ask,
                "quote_source": opt_q.get("source", "pending"),
                "entry_triggered": opt_sym in self.triggered_entries,
                "pending_entry": opt_sym in self.pending_entry_symbols,
            })
        return rows

    def _load_persisted_positions(self) -> None:
        pos_file = self.state_dir / "managed_positions.json"
        if not pos_file.exists():
            return
        try:
            raw = json.loads(pos_file.read_text(encoding="utf-8"))
            for k, v in raw.items():
                self.managed_positions[k] = OptionPosition(**v)
                self.subscribe_targets.add(k)
                po = parse_option_symbol(k)
                if po:
                    self.subscribe_targets.add(po.ctpbee_underlying)
        except Exception:
            pass

    def _save_persisted_positions(self) -> None:
        pos_file = self.state_dir / "managed_positions.json"
        data = {k: asdict(v) for k, v in self.managed_positions.items()}
        pos_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
