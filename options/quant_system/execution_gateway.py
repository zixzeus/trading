"""Fail-closed 8-Gate Pre-Trade Risk Firewall & Dual-Channel Execution Gateways (Paper / TqKq / ctpbee)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time
from typing import Optional
from zoneinfo import ZoneInfo

from utils.credentials import get_ctpbee_connect_info, get_tqsdk_credentials
from .config import ExecutionConfig, LiquidityConfig, RiskConfig
from .symbol_mapper import parse_option_symbol, to_ctpbee_symbol, to_tq_symbol


SH_TZ = ZoneInfo("Asia/Shanghai")


@dataclass(frozen=True)
class OrderIntent:
    intent_id: str
    symbol: str                # Any canonical symbol (TqSdk, raw, or ctpbee)
    direction: str             # 'BUY' | 'SELL'
    offset: str                # 'OPEN' | 'CLOSE' | 'CLOSETODAY'
    qty: int
    limit_price: float
    option_tick: float
    multiplier: float
    fee_per_lot: float = 1.5
    bid: Optional[float] = None
    ask: Optional[float] = None
    bid_size: Optional[int] = None
    ask_size: Optional[int] = None
    lower_limit: Optional[float] = None
    upper_limit: Optional[float] = None
    reason: str = ""


def round_to_tick(price: float, tick: float, mode: str = "nearest") -> float:
    if tick <= 0:
        raise ValueError("tick must be positive")
    units = price / tick
    if mode == "ceil":
        return round(math.ceil(units - 1e-9) * tick, 6)
    if mode == "floor":
        return round(math.floor(units + 1e-9) * tick, 6)
    return round(round(units) * tick, 6)


class PreTradeRiskFirewall:
    """Institutional 8-Gate fail-closed risk firewall evaluated before ANY order leaves the system."""

    def __init__(
        self,
        risk_cfg: RiskConfig,
        liq_cfg: LiquidityConfig,
        exec_cfg: ExecutionConfig,
    ) -> None:
        self.risk_cfg = risk_cfg
        self.liq_cfg = liq_cfg
        self.exec_cfg = exec_cfg
        self._submitted_ids: set[str] = set()

    def check(
        self,
        intent: OrderIntent,
        equity: float,
        daily_pnl_rmb: float,
        open_underlying_cost_rmb: float,
        open_portfolio_cost_rmb: float,
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        # Gate 1: Symbol & structural validity (long-option-only check: SELL OPEN is strictly forbidden!)
        parsed = parse_option_symbol(intent.symbol)
        if parsed is None:
            reasons.append("G1_INVALID_OPTION_SYMBOL")
        if intent.direction not in ("BUY", "SELL") or intent.offset not in ("OPEN", "CLOSE", "CLOSETODAY"):
            reasons.append("G1_INVALID_DIRECTION_OR_OFFSET")
        if intent.direction == "SELL" and intent.offset == "OPEN":
            reasons.append("G1_NAKED_SHORT_OPTION_FORBIDDEN")
        if intent.direction == "BUY" and intent.offset != "OPEN":
            reasons.append("G1_BUY_CLOSE_SHORT_FORBIDDEN")
        if not isinstance(intent.qty, int) or intent.qty < 1:
            reasons.append("G1_NON_INTEGER_OR_ZERO_QTY")
        if intent.option_tick <= 0 or intent.multiplier <= 0 or intent.limit_price <= 0:
            reasons.append("G1_NONPOSITIVE_CONTRACT_PARAMS")

        # Gate 2: Live trading dual-key safety lock
        if self.exec_cfg.gateway_type == "ctpbee" and self.exec_cfg.ctp_env == "live":
            env_unlocked = os.getenv("ALLOW_LIVE_TRADING", "").strip().lower() == "true"
            if not (self.exec_cfg.confirm_live_trading and env_unlocked):
                reasons.append("G2_LIVE_TRADING_LOCKED_REQUIRE_DUAL_CONFIRM")

        # Gate 3: Strict limit-order tick alignment (no unbounded market orders)
        if intent.option_tick > 0 and intent.limit_price > 0:
            off_tick = abs(intent.limit_price / intent.option_tick - round(intent.limit_price / intent.option_tick))
            if off_tick > 1e-5:
                reasons.append("G3_LIMIT_PRICE_OFF_TICK")
            if intent.offset == "OPEN" and intent.limit_price <= self.liq_cfg.min_tick_multiple * intent.option_tick:
                reasons.append("G3_LOTTERY_TICK_FLOOR_BLOCKED")

        # Gate 4: Exchange upper/lower price limit buffer
        if intent.lower_limit is not None and intent.upper_limit is not None and intent.option_tick > 0:
            if intent.offset == "OPEN":
                if not (intent.lower_limit + intent.option_tick <= intent.limit_price <= intent.upper_limit - intent.option_tick):
                    reasons.append("G4_AT_OR_NEAR_PRICE_LIMIT")

        # Gate 5: Live order-book spread & depth gate (mandatory on OPEN when bid/ask provided)
        if intent.offset == "OPEN" and intent.bid is not None and intent.ask is not None:
            if not (0 < intent.bid < intent.ask):
                reasons.append("G5_EMPTY_OR_CROSSED_BOOK")
            else:
                mid = 0.5 * (intent.bid + intent.ask)
                rel_spread = (intent.ask - intent.bid) / mid
                max_ticks = int(getattr(self.liq_cfg, "max_spread_ticks", 0) or 0)
                tick_spread = (intent.ask - intent.bid) / intent.option_tick if intent.option_tick > 0 else 999.0
                if rel_spread > self.liq_cfg.max_relative_spread and (max_ticks <= 0 or tick_spread > max_ticks + 1e-6):
                    reasons.append("G5_WIDE_BID_ASK_SPREAD")
                max_ceil = round_to_tick(intent.ask + self.exec_cfg.limit_slippage_ticks * intent.option_tick, intent.option_tick)
                if intent.limit_price > max_ceil + 1e-6:
                    reasons.append("G5_LIMIT_EXCEEDS_SLIPPAGE_CEILING")
            if intent.ask_size is not None and intent.ask_size < min(intent.qty, self.liq_cfg.min_book_depth):
                reasons.append("G5_INSUFFICIENT_ASK_DEPTH")

        # Gate 6 & 7: Single-trade, per-underlying, and portfolio option-premium risk caps (applied on OPEN)
        if intent.offset == "OPEN":
            order_cost = intent.limit_price * intent.multiplier * intent.qty + 2.0 * intent.fee_per_lot * intent.qty
            fb_pct = float(self.risk_cfg.single_lot_fallback_max_pct or self.risk_cfg.risk_per_trade_pct)
            max_single = equity * (
                fb_pct if intent.qty == 1 else self.risk_cfg.risk_per_trade_pct * 1.05
            )
            if order_cost > max_single:
                reasons.append("G6_SINGLE_TRADE_BUDGET_EXCEEDED")
            if open_underlying_cost_rmb + order_cost > equity * self.risk_cfg.max_underlying_risk_pct:
                reasons.append("G7_UNDERLYING_CONCENTRATION_CAP")
            if open_portfolio_cost_rmb + order_cost > equity * self.risk_cfg.max_portfolio_premium_pct:
                reasons.append("G7_PORTFOLIO_PREMIUM_CAP")

        # Gate 8: Daily loss circuit breaker & idempotency guard
        if intent.offset == "OPEN" and daily_pnl_rmb <= -equity * self.risk_cfg.max_daily_loss_pct:
            reasons.append("G8_DAILY_LOSS_CIRCUIT_BREAKER")
        if intent.intent_id in self._submitted_ids:
            reasons.append("G8_DUPLICATE_ORDER_INTENT_ID")

        passed = len(reasons) == 0
        if passed:
            self._submitted_ids.add(intent.intent_id)
        return passed, reasons


class PaperGateway:
    """Deterministic local paper ledger gateway for dry-runs & automated integration tests."""

    def __init__(self, firewall: PreTradeRiskFirewall, state_dir: Path) -> None:
        self.firewall = firewall
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.state_dir / "paper_orders.jsonl"

    def submit_order(
        self,
        intent: OrderIntent,
        equity: float,
        daily_pnl_rmb: float = 0.0,
        open_underlying_cost_rmb: float = 0.0,
        open_portfolio_cost_rmb: float = 0.0,
    ) -> dict:
        ok, reasons = self.firewall.check(
            intent, equity, daily_pnl_rmb, open_underlying_cost_rmb, open_portfolio_cost_rmb
        )
        record = {
            "timestamp": datetime.now(SH_TZ).isoformat(),
            "gateway": "paper",
            "status": "FILLED_PAPER" if ok else "REJECTED_FIREWALL",
            "reasons": reasons,
            "tq_symbol": to_tq_symbol(intent.symbol) if parse_option_symbol(intent.symbol) else intent.symbol,
            "ctpbee_symbol": to_ctpbee_symbol(intent.symbol) if parse_option_symbol(intent.symbol) else intent.symbol,
            "intent": asdict(intent),
        }
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record


class TqKqGateway:
    """ShinnyTech TqKq simulated account limit-order execution gateway."""

    def __init__(self, firewall: PreTradeRiskFirewall) -> None:
        self.firewall = firewall

    def submit_limit_order_once(
        self,
        intent: OrderIntent,
        wait_seconds: float = 3.0,
    ) -> dict:
        from tqsdk import TqApi, TqAuth, TqKq

        u, p = get_tqsdk_credentials()
        tq_sym = to_tq_symbol(intent.symbol)
        api = TqApi(TqKq(), auth=TqAuth(u, p))
        try:
            acct = api.get_account()
            api.wait_update(deadline=time.time() + 2.0)
            equity = float(acct.balance) if math.isfinite(acct.balance) and acct.balance > 0 else self.firewall.risk_cfg.initial_capital
            ok, reasons = self.firewall.check(intent, equity, 0.0, 0.0, float(acct.market_value or 0.0))
            if not ok:
                return {"status": "REJECTED_FIREWALL", "reasons": reasons, "account_equity": equity}

            order = api.insert_order(
                symbol=tq_sym,
                direction=intent.direction,
                offset=intent.offset,
                limit_price=intent.limit_price,
                volume=intent.qty,
            )
            deadline = time.time() + wait_seconds
            while time.time() < deadline and order.status == "ALIVE":
                api.wait_update(deadline=deadline)

            if order.status == "ALIVE":
                api.cancel_order(order)
                api.wait_update(deadline=time.time() + 1.5)

            return {
                "status": str(order.status),
                "last_msg": str(order.last_msg),
                "volume_orign": int(order.volume_orign),
                "volume_left": int(order.volume_left),
                "tq_symbol": tq_sym,
                "account_equity": equity,
            }
        finally:
            api.close()


class CtpbeeGateway:
    """Direct CTP (`simnow` / `simnow_7x24` / dual-unlocked `live`) limit-order gateway via ctpbee."""

    def __init__(self, firewall: PreTradeRiskFirewall, ctp_env: str = "simnow") -> None:
        self.firewall = firewall
        self.ctp_env = ctp_env

    def build_ctpbee_order_request(self, intent: OrderIntent):
        """Construct native ctpbee `OrderRequest` with strict `OrderType.LIMIT`."""
        from ctpbee.constant import Direction, Exchange, Offset, OrderType, OrderRequest

        parsed = parse_option_symbol(intent.symbol)
        if not parsed:
            raise ValueError(f"Invalid option symbol: {intent.symbol}")

        ex_enum = getattr(Exchange, parsed.exchange)
        dir_enum = Direction.LONG if intent.direction == "BUY" else Direction.SHORT
        if intent.offset == "OPEN":
            off_enum = Offset.OPEN
        elif intent.offset == "CLOSETODAY" and parsed.exchange in ("SHFE", "INE"):
            off_enum = Offset.CLOSETODAY
        else:
            off_enum = Offset.CLOSE

        return OrderRequest(
            symbol=parsed.native_contract,
            exchange=ex_enum,
            direction=dir_enum,
            type=OrderType.LIMIT,
            volume=intent.qty,
            price=intent.limit_price,
            offset=off_enum,
        )

    def probe_connection_and_account(self, timeout_sec: float = 10.0) -> dict:
        """Read-only probe of CTP TD/MD login & account readiness via `utils.credentials`."""
        from ctpbee import CtpBee, CtpbeeApi

        conn_info = get_ctpbee_connect_info(self.ctp_env)
        state = {"connected": False, "inited": False, "contracts_seen": 0, "account_ready": False, "balance": None}

        class _ProbeExt(CtpbeeApi):
            def on_contract(self, contract) -> None:
                state["contracts_seen"] += 1
                state["connected"] = True

            def on_init(self, init: bool) -> None:
                state["inited"] = True
                state["connected"] = True

            def on_account(self, account) -> None:
                state["account_ready"] = True
                state["balance"] = float(getattr(account, "balance", 0.0) or 0.0)

        app = CtpBee(f"probe_{int(time.time())}", __name__)
        app.config.from_mapping({
            "CONNECT_INFO": conn_info,
            "INTERFACE": "ctp",
            "TD_FUNC": True,
        })
        app.add_extension(_ProbeExt("probe_ext"))
        app.start(log_output=False)
        t0 = time.time()
        try:
            while time.time() - t0 < timeout_sec:
                if state["inited"] and state["account_ready"]:
                    break
                time.sleep(0.3)
        finally:
            try:
                app.release()
            except Exception:
                pass
        return {"ctp_env": self.ctp_env, **state}
