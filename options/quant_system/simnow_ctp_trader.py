"""Thin `ctpbee` + `SimNow` Real-Time Adapter for `RealtimeOptionStrategyEngine`.

ZERO STRATEGY DUPLICATION:
- All pricing, 15m bar aggregation, breakout confirmation, S2 pyramid scaling, E_Composite exits,
  and 8-Gate PreTradeRiskFirewall checks live in platform-neutral `strategy_engine.py`.
- This module is strictly the `ctpbee` I/O adapter (`TickData` -> `QuoteTick`, `OrderIntent` -> `OrderRequest`,
  `TradeData` -> `FillEvent`, 15s stale-order cancel, and `SimNow` BrokerID=='9999' safety interlock).
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Optional
from zoneinfo import ZoneInfo

from ctpbee import CtpBee, CtpbeeApi
from ctpbee.constant import (
    CancelRequest,
    Exchange,
    OrderData,
    PositionData,
    Status,
    TickData,
    TradeData,
)

from utils.credentials import get_ctpbee_connect_info, get_tqsdk_credentials
from .config import DEFAULT_STATE_DIR, ExecutionConfig, SystemConfig
from .execution_gateway import CtpbeeGateway, OrderIntent
from .live_runner import run_eod_full_market_watchlist
from .strategy_engine import (
    FillEvent,
    Live15mBarAggregator,
    QuoteTick,
    RealtimeOptionStrategyEngine,
    canonicalize_instrument_symbol as canonicalize_ctpbee_symbol,
    clean_market_price,
)
from .symbol_mapper import parse_option_symbol


SH_TZ = ZoneInfo("Asia/Shanghai")

__all__ = [
    "Live15mBarAggregator",
    "SimNowOptionStrategyExt",
    "canonicalize_ctpbee_symbol",
    "normalize_ctp_direction",
    "normalize_ctp_offset",
    "normalize_ctp_order_id",
    "prewarm_underlying_15m_stats",
    "run_simnow_ctp_service",
    "verify_simnow_only_interlock",
]


def normalize_ctp_order_id(raw_oid: Any) -> str:
    """Strip ctpbee gateway prefix (e.g. 'ctp.1_-658809168_1' -> '1_-658809168_1') for CancelRequest & OrderData."""
    s = str(raw_oid or "").strip()
    if "." in s:
        prefix, rest = s.split(".", 1)
        if prefix and rest:
            return rest
    return s


def normalize_ctp_direction(raw_dir: Any) -> str:
    """Normalize ctpbee Direction enum / Chinese value / string into 'BUY' or 'SELL'."""
    name = str(getattr(raw_dir, "name", raw_dir or "")).upper()
    val = str(getattr(raw_dir, "value", raw_dir or "")).upper()
    if "LONG" in name or "BUY" in name or "多" in val or "LONG" in val or "BUY" in val:
        return "BUY"
    return "SELL"


def normalize_ctp_offset(raw_offset: Any) -> str:
    """Normalize ctpbee Offset enum / Chinese value / string into 'OPEN', 'CLOSETODAY', or 'CLOSE'."""
    name = str(getattr(raw_offset, "name", raw_offset or "")).upper()
    val = str(getattr(raw_offset, "value", raw_offset or "")).upper()
    if "OPEN" in name or "开" in val:
        return "OPEN"
    if "CLOSETODAY" in name or "平今" in val:
        return "CLOSETODAY"
    return "CLOSE"


def verify_simnow_only_interlock(ctp_env: str, conn_info: dict) -> None:
    """Hard safety lock: unconditionally block live broker credentials in SimNow adapter."""
    if ctp_env not in ("simnow", "simnow_7x24"):
        raise RuntimeError(f"SAFETY INTERLOCK: simnow_ctp_trader only permits simnow/simnow_7x24, got {ctp_env!r}!")
    broker_id = str(conn_info.get("brokerid", "")).strip()
    if broker_id != "9999":
        raise RuntimeError(f"SAFETY INTERLOCK: BrokerID must be SimNow '9999', got {broker_id!r}! Live trading blocked.")
    if os.getenv("ALLOW_LIVE_TRADING", "").strip().lower() == "true":
        os.environ.pop("ALLOW_LIVE_TRADING", None)


def prewarm_underlying_15m_stats(watchlist: list[dict]) -> dict[str, dict[str, Any]]:
    """Fetch recent 15m underlying bars & live quote seeds via TqSdk on startup."""
    if not watchlist:
        return {}
    try:
        from tqsdk import TqApi, TqAuth
        u, p = get_tqsdk_credentials()
        api = TqApi(auth=TqAuth(u, p))
    except Exception:
        return {}

    stats: dict[str, dict[str, Any]] = {"bars": {}, "seed_quotes": {}}
    try:
        tq_syms: list[str] = []
        for w in watchlist:
            po = parse_option_symbol(w["tq_symbol"])
            if not po:
                continue
            tq_syms.extend([po.tq_symbol, po.tq_underlying])
            ctp_und = po.ctpbee_underlying
            try:
                kl = api.get_kline_serial(po.tq_underlying, 900, 24).dropna(subset=["close"])
                if not kl.empty:
                    stats["bars"][ctp_und] = {
                        "mean_vol": max(float(kl["volume"].tail(16).mean()), 1.0),
                        "orb_high": float(kl["high"].tail(2).max()),
                        "orb_low": float(kl["low"].tail(2).min()),
                    }
            except Exception:
                continue
        uniq_syms = sorted(set(tq_syms))
        if uniq_syms:
            try:
                q_list = api.get_quote_list(uniq_syms)
                api.wait_update(deadline=time.time() + 1.5)
                for sym_tq, q in zip(uniq_syms, q_list):
                    c_sym = canonicalize_ctpbee_symbol(sym_tq)
                    lp = clean_market_price(getattr(q, "last_price", 0.0)) or clean_market_price(getattr(q, "pre_settlement", 0.0))
                    if lp > 0:
                        stats["seed_quotes"][c_sym] = {
                            "dt": str(getattr(q, "datetime", ""))[:19],
                            "last_price": lp,
                            "bid1": clean_market_price(getattr(q, "bid_price1", 0.0)),
                            "ask1": clean_market_price(getattr(q, "ask_price1", 0.0)),
                            "bid_vol1": int(getattr(q, "bid_volume1", 0) or 0),
                            "ask_vol1": int(getattr(q, "ask_volume1", 0) or 0),
                            "upper_limit": clean_market_price(getattr(q, "upper_limit", 0.0)),
                            "lower_limit": clean_market_price(getattr(q, "lower_limit", 0.0)),
                            "volume": int(getattr(q, "volume", 0) or 0),
                            "source": "tq_live_seed",
                        }
            except Exception:
                pass
    finally:
        api.close()
    return stats


class SimNowOptionStrategyExt(CtpbeeApi):
    """Thin `ctpbee` event adapter delegating 100% of strategy decisions to `RealtimeOptionStrategyEngine`."""

    def __init__(
        self,
        name: str,
        cfg: SystemConfig,
        watchlist: list[dict],
        prewarm_stats: dict[str, Any],
        state_dir: Path = DEFAULT_STATE_DIR,
        ctp_env: str = "simnow",
    ) -> None:
        state_dir.mkdir(parents=True, exist_ok=True)
        super().__init__(name, cache_path=str(state_dir))
        self.cfg = cfg
        self.ctp_env = ctp_env
        self.state_dir = state_dir

        exec_cfg = ExecutionConfig(
            gateway_type="ctpbee",
            ctp_env=ctp_env,
            confirm_live_trading=False,  # Hard-locked False
            state_dir=state_dir,
        )
        self.engine = RealtimeOptionStrategyEngine(
            cfg=cfg,
            watchlist=watchlist,
            exec_cfg=exec_cfg,
            prewarm_stats=prewarm_stats,
            state_dir=state_dir,
        )
        self.ctp_gw = CtpbeeGateway(self.engine.firewall, ctp_env=ctp_env)

        self.inited: bool = False
        self.contracts_synced: int = 0
        self.subscribed_symbols: set[str] = set()
        self.simnow_balance: float = 0.0
        self.simnow_available: float = 0.0
        self.active_orders: dict[str, dict[str, Any]] = {}
        self.broker_positions: dict[str, dict[str, Any]] = {}
        self.ticks_received: int = 0
        self.orders_sent: int = 0
        self.trades_filled: int = 0
        self.last_heartbeat_ts: float = 0.0
        self._lock = threading.RLock()
        self._submitted_order_ids: set[str] = set()
        self._terminal_orders: dict[str, str] = {}
        self._seen_trade_keys: set[str] = set()
        self._flushed_engine_event_idx: int = 0

        self.status_file = self.state_dir / "simnow_live_status.json"
        self.events_file = self.state_dir / "simnow_events.jsonl"

    @property
    def subscribe_targets(self) -> set[str]:
        return self.engine.subscribe_targets

    def effective_sizing_equity(self) -> float:
        """Cap virtual SimNow balance (~21M) to realistic RiskConfig.initial_capital (¥300,000)."""
        if self.simnow_balance > 0:
            return min(self.simnow_balance, self.cfg.risk.initial_capital)
        return self.cfg.risk.initial_capital

    def _log_event(self, event_type: str, payload: dict[str, Any]) -> None:
        rec = {"ts": datetime.now(SH_TZ).isoformat(), "ctp_env": self.ctp_env, "event": event_type, **payload}
        with self.events_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _flush_engine_events(self) -> None:
        while self._flushed_engine_event_idx < len(self.engine.events_log):
            ev = dict(self.engine.events_log[self._flushed_engine_event_idx])
            self._flushed_engine_event_idx += 1
            ev_type = str(ev.pop("event", "ENGINE_DIAGNOSTIC"))
            self._log_event(ev_type, ev)

    def _persist_status(self) -> None:
        self._flush_engine_events()
        with self._lock:
            active_orders_snap = {k: dict(v) for k, v in self.active_orders.items()}
            broker_pos_snap = {k: dict(v) for k, v in self.broker_positions.items()}
        snap = {
            "updated_at": datetime.now(SH_TZ).isoformat(),
            "ctp_env": self.ctp_env,
            "engine_core": "RealtimeOptionStrategyEngine (Platform-Agnostic)",
            "live_trading_locked": True,
            "inited": self.inited,
            "contracts_synced": self.contracts_synced,
            "simnow_raw_balance": round(self.simnow_balance, 2),
            "effective_sizing_equity_rmb": round(self.effective_sizing_equity(), 2),
            "subscribed_symbols": sorted(self.subscribed_symbols),
            "ticks_received": self.ticks_received,
            "orders_sent": self.orders_sent,
            "trades_filled": self.trades_filled,
            "latest_quotes": self.engine.latest_ticks,
            "broker_positions": broker_pos_snap,
            "watchlist_armed": self.engine.watchlist_status_rows(),
            "active_orders": active_orders_snap,
            "recent_engine_events": self.engine.events_log[-15:],
        }
        tmp = self.status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.status_file)

    # ------------------------------------------------------------------
    # ctpbee I/O callbacks -> forward into platform-neutral engine
    # ------------------------------------------------------------------
    def on_contract(self, contract) -> None:
        self.contracts_synced += 1
        sym = canonicalize_ctpbee_symbol(str(contract.local_symbol))
        if sym in self.subscribe_targets and sym not in self.subscribed_symbols:
            self.action.subscribe(contract.local_symbol)
            self.subscribed_symbols.add(sym)

    def on_init(self, init: bool) -> None:
        self.inited = bool(init)
        for sym in list(self.subscribe_targets):
            if sym not in self.subscribed_symbols:
                self.action.subscribe(sym)
                self.subscribed_symbols.add(sym)
        self._log_event("ENGINE_INIT_READY", {"contracts_synced": self.contracts_synced, "subscribed": sorted(self.subscribed_symbols)})
        self._persist_status()

    def on_account(self, account) -> None:
        bal = float(getattr(account, "balance", 0.0) or 0.0)
        avail = float(getattr(account, "available", 0.0) or 0.0)
        if bal > 0:
            self.simnow_balance = bal
            self.simnow_available = avail

    def on_position(self, position: PositionData) -> None:
        vol = int(getattr(position, "volume", 0) or 0)
        yd_vol = int(getattr(position, "yd_volume", 0) or 0)
        sym = canonicalize_ctpbee_symbol(str(position.local_symbol))
        avg_px = clean_market_price(getattr(position, "open_price", 0.0)) or clean_market_price(getattr(position, "price", 0.0))
        if normalize_ctp_direction(getattr(position, "direction", "")) == "BUY":
            self.engine.sync_broker_long_position(sym, vol, yd_vol, avg_price=avg_px)
            with self._lock:
                if vol > 0:
                    self.broker_positions[sym] = {
                        "local_symbol": sym,
                        "volume": vol,
                        "yd_volume": yd_vol,
                        "price": avg_px,
                    }
                else:
                    self.broker_positions.pop(sym, None)
            if vol > 0:
                for target_sym in list(self.subscribe_targets):
                    if target_sym not in self.subscribed_symbols:
                        try:
                            self.action.subscribe(target_sym)
                            self.subscribed_symbols.add(target_sym)
                        except Exception:
                            pass
            self._persist_status()

    def on_tick(self, tick: TickData) -> None:
        self.ticks_received += 1
        self._check_stale_orders()

        q_tick = QuoteTick(
            symbol=str(tick.local_symbol),
            last_price=clean_market_price(tick.last_price),
            volume=int(tick.volume or 0),
            dt=tick.datetime if isinstance(tick.datetime, datetime) else datetime.now(SH_TZ),
            bid1=clean_market_price(tick.bid_price_1),
            ask1=clean_market_price(tick.ask_price_1),
            bid_vol1=int(tick.bid_volume_1 or 0),
            ask_vol1=int(tick.ask_volume_1 or 0),
            upper_limit=clean_market_price(tick.limit_up),
            lower_limit=clean_market_price(tick.limit_down),
            source="simnow_ctp_md",
        )
        intents = self.engine.on_quote_tick(q_tick, effective_equity=self.effective_sizing_equity())
        self._flush_engine_events()
        for intent in intents:
            self._submit_ctp_intent(intent)

        if time.time() - self.last_heartbeat_ts >= 10.0:
            self.last_heartbeat_ts = time.time()
            self._persist_status()

    def _submit_ctp_intent(self, intent: OrderIntent) -> Optional[str]:
        po = parse_option_symbol(intent.symbol)
        if not po:
            return None
        req = self.ctp_gw.build_ctpbee_order_request(intent)
        raw_order_id = self.action.send_order(req)
        order_id = normalize_ctp_order_id(raw_order_id)
        if not order_id:
            if intent.direction == "BUY" and intent.offset == "OPEN":
                self.engine.clear_pending_entry(po.ctpbee_symbol, filled=False)
            return None

        with self._lock:
            self.orders_sent += 1
            self._submitted_order_ids.add(order_id)
            meta: dict[str, Any] = {
                "order_id": order_id,
                "local_order_id": str(raw_order_id),
                "local_symbol": po.ctpbee_symbol,
                "symbol": po.native_contract,
                "exchange": po.exchange,
                "direction": intent.direction,
                "offset": intent.offset,
                "qty": intent.qty,
                "traded_qty": 0,
                "price": intent.limit_price,
                "submitted_ts": time.time(),
                "status": "SUBMITTED",
                "reason": intent.reason,
            }
            self._log_event("ORDER_SUBMITTED_SIMNOW", meta)
            term_st = self._terminal_orders.get(order_id)
            if term_st is not None:
                meta["status"] = term_st
                if term_st in ("CANCELLED", "REJECTED"):
                    if intent.direction == "BUY" and intent.offset == "OPEN":
                        self.engine.clear_pending_entry(po.ctpbee_symbol, filled=False)
                    else:
                        self.engine.clear_pending_exit(po.ctpbee_symbol)
                self._log_event("ORDER_TERMINAL", {"order_id": order_id, "final_status": term_st, "local_symbol": po.ctpbee_symbol})
            else:
                self.active_orders[order_id] = meta
        return order_id

    def _check_stale_orders(self) -> None:
        now = time.time()
        to_cancel: list[tuple[str, dict[str, Any]]] = []
        with self._lock:
            for oid, meta in list(self.active_orders.items()):
                if meta.get("status") in ("SUBMITTING", "SUBMITTED", "NOTTRADED", "PARTTRADED") and not meta.get("cancel_sent"):
                    if now - float(meta["submitted_ts"]) >= self.cfg.execution.stale_order_timeout_sec:
                        meta["cancel_sent"] = True
                        to_cancel.append((oid, dict(meta)))

        for oid, meta in to_cancel:
            clean_oid = normalize_ctp_order_id(oid)
            try:
                parts = clean_oid.split("_")
                if len(parts) != 3:
                    raise ValueError(f"Unexpected CTP order_id format: {clean_oid!r}")
                int(parts[0])
                int(parts[1])
                ex_enum = getattr(Exchange, meta["exchange"])
                self.action.cancel_order(CancelRequest(order_id=clean_oid, symbol=meta["symbol"], exchange=ex_enum))
                self._log_event("STALE_ORDER_CANCEL_REQUESTED", {"order_id": clean_oid, "local_symbol": meta["local_symbol"]})
            except Exception as exc:
                self._log_event(
                    "STALE_ORDER_CANCEL_FAILED",
                    {"order_id": clean_oid, "local_symbol": meta["local_symbol"], "error": str(exc)},
                )

    def on_order(self, order: OrderData) -> None:
        oid = normalize_ctp_order_id(getattr(order, "order_id", "") or getattr(order, "local_order_id", ""))
        if not oid:
            return
        st_name = order.status.name if hasattr(order.status, "name") else str(order.status)
        is_terminal = order.status in (Status.ALLTRADED, Status.CANCELLED, Status.REJECTED) or st_name in (
            "ALLTRADED",
            "CANCELLED",
            "REJECTED",
        )
        is_local = bool(getattr(order, "is_local", True))
        should_persist = False

        with self._lock:
            if is_terminal and (is_local or oid in self._submitted_order_ids or oid in self.active_orders):
                self._terminal_orders[oid] = st_name
                if len(self._terminal_orders) > 1000:
                    oldest_key = next(iter(self._terminal_orders))
                    self._terminal_orders.pop(oldest_key, None)

            if oid in self.active_orders:
                should_persist = True
                self.active_orders[oid]["status"] = st_name
                traded = int(getattr(order, "traded", 0) or 0)
                if traded > 0:
                    self.active_orders[oid]["traded_qty"] = traded
                if is_terminal:
                    done = self.active_orders.pop(oid)
                    if order.status in (Status.CANCELLED, Status.REJECTED) or st_name in ("CANCELLED", "REJECTED"):
                        if done.get("direction") == "BUY" and done.get("offset") == "OPEN":
                            was_filled = int(done.get("traded_qty") or 0) > 0
                            self.engine.clear_pending_entry(done["local_symbol"], filled=was_filled)
                        else:
                            self.engine.clear_pending_exit(done["local_symbol"])
                    self._log_event("ORDER_TERMINAL", {"order_id": oid, "final_status": st_name, "local_symbol": done["local_symbol"]})

        if should_persist or self.inited:
            self._persist_status()

    def on_trade(self, trade: TradeData) -> None:
        oid = normalize_ctp_order_id(getattr(trade, "order_id", "") or getattr(trade, "local_order_id", ""))
        raw_tid = (
            getattr(trade, "tradeid", None)
            or getattr(trade, "trade_id", None)
            or getattr(trade, "local_trade_id", "")
        )
        trade_id = str(raw_tid or "").strip()
        raw_sym = getattr(trade, "local_symbol", "") or f"{getattr(trade, 'symbol', '')}.{getattr(getattr(trade, 'exchange', ''), 'value', getattr(trade, 'exchange', ''))}"
        sym = canonicalize_ctpbee_symbol(str(raw_sym))
        direction = normalize_ctp_direction(getattr(trade, "direction", ""))
        offset = normalize_ctp_offset(getattr(trade, "offset", ""))
        price = clean_market_price(getattr(trade, "price", 0.0))
        qty = int(getattr(trade, "volume", 0) or 0)
        if not sym or qty <= 0 or price <= 0:
            return

        trade_key = f"{sym}|{trade_id or oid}|{direction}|{offset}|{qty}|{price}"
        is_own_trade = bool(getattr(trade, "is_local", True))

        with self._lock:
            if trade_key in self._seen_trade_keys:
                return
            self._seen_trade_keys.add(trade_key)
            if oid and (oid in self._submitted_order_ids or oid in self.active_orders):
                is_own_trade = True
            if not is_own_trade:
                # Replayed prior-session trade on CTP THOST_TERT_RESTART login/reconnect;
                # open holdings from prior sessions are synced authoritatively via on_position().
                return

            self.trades_filled += 1
            if oid in self.active_orders:
                new_traded = int(self.active_orders[oid].get("traded_qty", 0)) + qty
                self.active_orders[oid]["traded_qty"] = new_traded
                if new_traded >= int(self.active_orders[oid].get("qty", 0)):
                    done = self.active_orders.pop(oid)
                    self._terminal_orders[oid] = "ALLTRADED"
                    self._log_event("ORDER_TERMINAL", {"order_id": oid, "final_status": "ALLTRADED", "local_symbol": done["local_symbol"]})

        fill = FillEvent(
            symbol=sym,
            direction=direction,
            offset=offset,
            price=price,
            qty=qty,
            trade_id=trade_id,
        )
        pos = self.engine.on_fill(fill)
        with self._lock:
            if pos is not None and pos.qty > 0:
                self.broker_positions[sym] = {
                    "local_symbol": sym,
                    "volume": int(pos.qty),
                    "yd_volume": int(self.engine.yd_long_positions.get(sym, 0)),
                    "price": round(float(pos.avg_entry_price), 4),
                }
            elif direction == "SELL":
                self.broker_positions.pop(sym, None)

        try:
            self.action.query_position()
        except Exception:
            pass

        self._log_event("TRADE_FILLED_SIMNOW", {
            "order_id": oid,
            "local_symbol": sym,
            "direction": fill.direction,
            "offset": fill.offset,
            "price": fill.price,
            "volume": fill.qty,
            "trade_id": fill.trade_id,
        })
        self._persist_status()


def run_simnow_ctp_service(
    ctp_env: str = "simnow",
    duration_seconds: float = 0.0,
    refresh_watchlist: bool = False,
) -> dict[str, Any]:
    """Start real-time `ctpbee` SimNow simulated trading service backed by `RealtimeOptionStrategyEngine`."""
    conn_info = get_ctpbee_connect_info(ctp_env)
    verify_simnow_only_interlock(ctp_env, conn_info)

    cfg = SystemConfig()
    watch_path = DEFAULT_STATE_DIR / "watchlist_latest.json"
    if refresh_watchlist or not watch_path.exists() or (time.time() - watch_path.stat().st_mtime) > 28800:
        watchlist = run_eod_full_market_watchlist(cfg, DEFAULT_STATE_DIR)
    else:
        watchlist = json.loads(watch_path.read_text(encoding="utf-8"))

    prewarm = prewarm_underlying_15m_stats(watchlist)
    ext = SimNowOptionStrategyExt(
        name="simnow_quant_option",
        cfg=cfg,
        watchlist=watchlist,
        prewarm_stats=prewarm,
        state_dir=DEFAULT_STATE_DIR,
        ctp_env=ctp_env,
    )

    app = CtpBee(f"simnow_opt_{int(time.time())}", __name__)
    app.config.from_mapping({
        "CONNECT_INFO": conn_info,
        "INTERFACE": "ctp",
        "TD_FUNC": True,
        "REFRESH_INTERVAL": 2.0,
    })
    app.add_extension(ext)

    stop_flag = {"stop": False}

    def _handle_sig(_signum, _frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    print(
        f"[SimNow-CTP] Starting thin ctpbee adapter over RealtimeOptionStrategyEngine on env={ctp_env!r} "
        f"(BrokerID={conn_info['brokerid']}, Live-Trading=HARD_LOCKED_OFF, Watchlist={len(watchlist)} contracts)...",
        flush=True,
    )
    app.start(log_output=True)
    t0 = time.time()
    eager_sub_done = False
    last_pos_query_ts = 0.0
    last_inst_query_ts = t0
    try:
        while not stop_flag["stop"]:
            time.sleep(1.0)
            now_ts = time.time()
            trader = getattr(app, "trader", None)
            if trader is not None:
                # If initial reqQryInstrument in onRspSettlementInfoConfirm was dropped/throttled by SimNow,
                # retry reqQryInstrument once login succeeds and contracts remain unsynced.
                login_ok = bool(getattr(trader, "login_required", False))
                contract_ok = bool(getattr(trader, "contract_required", False))
                if login_ok and (not contract_ok) and ext.contracts_synced == 0 and (now_ts - last_inst_query_ts >= 12.0):
                    try:
                        trader.reqid = int(getattr(trader, "reqid", 0)) + 1
                        trader.reqQryInstrument({}, trader.reqid)
                    except Exception:
                        pass
                    last_inst_query_ts = now_ts

                if contract_ok:
                    pos_ready = bool(getattr(trader, "position_required", False))
                    need_initial_pos = (not pos_ready) and (now_ts - last_pos_query_ts >= 1.3)
                    need_periodic_pos = pos_ready and ext.inited and (now_ts - last_pos_query_ts >= 60.0)
                    if need_initial_pos or need_periodic_pos:
                        try:
                            app.action.query_position()
                        except Exception:
                            pass
                        last_pos_query_ts = now_ts

            if (now_ts - t0) >= 6.0 and getattr(app.market, "login_status", True):
                missing_subs = [s for s in list(ext.subscribe_targets) if s not in ext.subscribed_symbols]
                if not eager_sub_done or missing_subs:
                    targets = list(ext.subscribe_targets) if not eager_sub_done else missing_subs
                    for sym in targets:
                        try:
                            app.action.subscribe(sym)
                            ext.subscribed_symbols.add(sym)
                        except Exception:
                            pass
                    eager_sub_done = True
                    ext._persist_status()
            if now_ts - ext.last_heartbeat_ts >= 15.0:
                ext.last_heartbeat_ts = now_ts
                ext._persist_status()
            if duration_seconds > 0 and (now_ts - t0) >= duration_seconds:
                break
    finally:
        ext._persist_status()
        try:
            app.release()
        except Exception:
            pass

    return json.loads(ext.status_file.read_text(encoding="utf-8")) if ext.status_file.exists() else {}
