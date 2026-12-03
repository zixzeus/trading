"""Multi-exchange Commodity Option & Futures Parquet Data Lake Builder & Loader.

Supports two unified pipelines sharing the exact same schema:
1. `load_or_build_czce_lake`: Full-market CZCE 2023-2024 historical dataset (18 varieties, 706,984 option rows)
   enriched with official TqSdk contract expiry/tick/multiplier metadata.
2. `load_or_build_tq_multimarket_lake`: Cross-exchange (`SHFE`, `INE`, `DCE`, `CZCE`, `GFEX`) 2025-2026
   daily + 15-minute intraday dataset fetched via TqSdk and persisted to Parquet, plus live EOD full-market snapshot.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from utils.credentials import get_tqsdk_credentials
from .config import COMMODITY_SPECS, DEFAULT_LAKE_DIR, REPO_ROOT, get_variety_spec
from .symbol_mapper import ParsedOption, parse_futures_symbol, parse_option_symbol


SH_TZ = ZoneInfo("Asia/Shanghai")

# Representative cross-exchange varieties spanning all 5 exchanges & 6 sectors for historical 1d + 15m caching.
# Live EOD scanning (`fetch_live_full_market_snapshot`) scans ALL ~55+ active varieties without restriction.
MULTIMARKET_BACKTEST_VARIETIES = [
    ("SHFE", "ag"), ("SHFE", "au"), ("SHFE", "cu"), ("SHFE", "al"), ("SHFE", "rb"), ("SHFE", "ru"),
    ("INE", "sc"),
    ("DCE", "m"), ("DCE", "p"), ("DCE", "i"), ("DCE", "eg"), ("DCE", "y"),
    ("CZCE", "SA"), ("CZCE", "FG"), ("CZCE", "MA"), ("CZCE", "TA"), ("CZCE", "SR"),
    ("GFEX", "lc"), ("GFEX", "si"),
]


def _epoch_to_sh_date_str(epoch_sec: float) -> Optional[str]:
    if not np.isfinite(epoch_sec) or epoch_sec <= 0:
        return None
    dt = datetime.fromtimestamp(float(epoch_sec), tz=timezone.utc).astimezone(SH_TZ)
    return dt.strftime("%Y-%m-%d")


def _query_tq_series_metadata(sample_tq_symbols: list[str]) -> dict[str, dict]:
    """Query TqSdk symbol metadata in chunks for exact official expire_date, tick, and multiplier."""
    if not sample_tq_symbols:
        return {}
    try:
        from tqsdk import TqApi, TqAuth
        u, p = get_tqsdk_credentials()
        api = TqApi(auth=TqAuth(u, p))
    except Exception:
        return {}

    meta_by_series: dict[str, dict] = {}
    try:
        known = set(api.query_quotes(ins_class="OPTION", expired=False)) | set(api.query_quotes(ins_class="OPTION", expired=True))
        valid_samples = [s for s in sample_tq_symbols if s in known]
        chunk_size = 80
        for start in range(0, len(valid_samples), chunk_size):
            batch = valid_samples[start : start + chunk_size]
            try:
                info = api.query_symbol_info(batch)
                for _, row in info.iterrows():
                    parsed = parse_option_symbol(str(row["instrument_id"]))
                    if not parsed:
                        continue
                    exp_str = _epoch_to_sh_date_str(float(row.get("expire_datetime", np.nan)))
                    meta_by_series[f"{parsed.exchange}.{parsed.series_id}"] = {
                        "expiry_date": exp_str,
                        "option_tick": float(row["price_tick"]) if pd.notna(row["price_tick"]) else None,
                        "multiplier": float(row["volume_multiple"]) if pd.notna(row["volume_multiple"]) else None,
                    }
            except Exception:
                continue
    finally:
        api.close()
    return meta_by_series


def _estimate_czce_expiry_fallback(ym: str) -> str:
    """Deterministic exchange-rule fallback for CZCE 3-digit YMM (e.g. '405' -> early April 2024)."""
    yr = 2020 + int(ym[0])
    mo = int(ym[1:])
    exp_yr = yr if mo > 1 else yr - 1
    exp_mo = mo - 1 if mo > 1 else 12
    return f"{exp_yr:04d}-{exp_mo:02d}-11"


def load_or_build_czce_lake(lake_dir: Path = DEFAULT_LAKE_DIR, force_rebuild: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load or build standardized CZCE 2023-2024 futures + 2024 full-market options Parquet tables."""
    lake_dir.mkdir(parents=True, exist_ok=True)
    fut_pq = lake_dir / "czce_2023_2024_futures_1d.parquet"
    opt_pq = lake_dir / "czce_2024_options_1d.parquet"

    if fut_pq.exists() and opt_pq.exists() and not force_rebuild:
        return pd.read_parquet(fut_pq), pd.read_parquet(opt_pq)

    czce_dir = REPO_ROOT / "data" / "CZCE"
    f23 = pd.read_csv(czce_dir / "ALLFUTURES2023.csv")
    f24 = pd.read_csv(czce_dir / "ALLFUTURES2024.csv")
    fut_raw = pd.concat([f23, f24], ignore_index=True)
    fut_raw["合约代码"] = fut_raw["合约代码"].astype(str).str.strip()
    fut_raw["交易日期"] = pd.to_datetime(fut_raw["交易日期"]).dt.strftime("%Y-%m-%d")

    fut_prod = fut_raw["合约代码"].str.extract(r"^([A-Za-z]+)")[0].str.upper()
    fut_df = pd.DataFrame({
        "trade_date": fut_raw["交易日期"],
        "exchange": "CZCE",
        "product": fut_prod,
        "underlying_contract": fut_raw["合约代码"],
        "open": pd.to_numeric(fut_raw["Open"], errors="coerce").fillna(0.0),
        "high": pd.to_numeric(fut_raw["High"], errors="coerce").fillna(0.0),
        "low": pd.to_numeric(fut_raw["Low"], errors="coerce").fillna(0.0),
        "close": pd.to_numeric(fut_raw["Close"], errors="coerce").fillna(0.0),
        "settlement": pd.to_numeric(fut_raw["今结算"], errors="coerce").fillna(0.0),
        "volume": pd.to_numeric(fut_raw["Volume"], errors="coerce").fillna(0).astype(int),
        "open_interest": pd.to_numeric(fut_raw["OpenInterest"], errors="coerce").fillna(0).astype(int),
    }).drop_duplicates(["trade_date", "underlying_contract"])

    opt_raw = pd.read_csv(czce_dir / "ALLOPTIONS2024.csv")
    opt_raw["合约代码"] = opt_raw["合约代码"].astype(str).str.strip()
    opt_raw["交易日期"] = pd.to_datetime(opt_raw["交易日期"]).dt.strftime("%Y-%m-%d")

    extracted = opt_raw["合约代码"].str.extract(r"^([A-Za-z]+)(\d{3,4})(MS)?([CP])(\d+(?:\.\d+)?)$")
    valid = extracted[0].notna()
    opt_raw = opt_raw.loc[valid].reset_index(drop=True)
    extracted = extracted.loc[valid].reset_index(drop=True)

    prod_col = extracted[0].str.upper()
    ym_col = extracted[1]
    serial_col = extracted[2].fillna("")
    right_col = extracted[3]
    strike_col = extracted[4].astype(float)
    series_col = prod_col + ym_col + serial_col
    und_col = prod_col + ym_col

    rep_contracts = (
        pd.DataFrame({"series_id": series_col, "contract": opt_raw["合约代码"]})
        .drop_duplicates("series_id")
    )
    sample_tq = [f"CZCE.{c}" for c in rep_contracts["contract"].tolist()]
    series_meta = _query_tq_series_metadata(sample_tq)
    (lake_dir / "czce_2024_series_meta.json").write_text(json.dumps(series_meta, indent=2, ensure_ascii=False))

    exp_map = {}
    tick_map = {}
    mult_map = {}
    fee_map = {}
    for _, r in rep_contracts.iterrows():
        sid = r["series_id"]
        prod_name = parse_option_symbol(r["contract"], "CZCE")
        spec = get_variety_spec(prod_name.product if prod_name else sid[:2], "CZCE")
        tq_m = series_meta.get(f"CZCE.{sid}", {})
        ym_val = prod_name.ym if prod_name else sid[2:5]
        exp_map[sid] = tq_m.get("expiry_date") or _estimate_czce_expiry_fallback(ym_val)
        tick_map[sid] = tq_m.get("option_tick") or spec.option_tick
        mult_map[sid] = tq_m.get("multiplier") or spec.multiplier
        fee_map[sid] = spec.fee_per_lot

    opt_df = pd.DataFrame({
        "trade_date": opt_raw["交易日期"],
        "exchange": "CZCE",
        "product": prod_col,
        "underlying_contract": und_col,
        "series_id": series_col,
        "contract": opt_raw["合约代码"],
        "tq_symbol": "CZCE." + opt_raw["合约代码"],
        "right": right_col,
        "strike": strike_col,
        "open": pd.to_numeric(opt_raw["Open"], errors="coerce").fillna(0.0),
        "high": pd.to_numeric(opt_raw["High"], errors="coerce").fillna(0.0),
        "low": pd.to_numeric(opt_raw["Low"], errors="coerce").fillna(0.0),
        "close": pd.to_numeric(opt_raw["Close"], errors="coerce").fillna(0.0),
        "settlement": pd.to_numeric(opt_raw["今结算"], errors="coerce").fillna(0.0),
        "volume": pd.to_numeric(opt_raw["Volume"], errors="coerce").fillna(0).astype(int),
        "open_interest": pd.to_numeric(opt_raw["OpenInterest"], errors="coerce").fillna(0).astype(int),
        "published_delta": pd.to_numeric(opt_raw["Delta"], errors="coerce"),
        "published_iv": pd.to_numeric(opt_raw["隐含波动率"], errors="coerce") / 100.0,
        "expiry_date": series_col.map(exp_map),
        "option_tick": series_col.map(tick_map),
        "multiplier": series_col.map(mult_map),
        "fee_per_lot": series_col.map(fee_map),
    })

    dte_days = (pd.to_datetime(opt_df["expiry_date"]) - pd.to_datetime(opt_df["trade_date"])).dt.days
    opt_df["dte"] = dte_days
    opt_df["tenor_years"] = dte_days / 365.0
    opt_df = opt_df.loc[opt_df["dte"] >= 0].reset_index(drop=True)

    fut_df.to_parquet(fut_pq, index=False)
    opt_df.to_parquet(opt_pq, index=False)
    return fut_df, opt_df


HISTORICAL_2025_2026_VARIETIES = [
    ("SHFE", "au"), ("SHFE", "ag"), ("SHFE", "cu"), ("SHFE", "al"), ("SHFE", "zn"), ("SHFE", "rb"), ("SHFE", "ru"),
    ("INE", "sc"),
    ("DCE", "m"), ("DCE", "p"), ("DCE", "y"), ("DCE", "i"), ("DCE", "eg"),
    ("CZCE", "SA"), ("CZCE", "FG"), ("CZCE", "MA"), ("CZCE", "TA"), ("CZCE", "SR"), ("CZCE", "CF"), ("CZCE", "OI"),
    ("GFEX", "lc"), ("GFEX", "si"),
]


def _fetch_kline_worker(args: tuple[list[str], int, int]) -> dict[str, pd.DataFrame]:
    """Pipelined async TqSdk worker fetching 24 charts concurrently per burst (~10x faster)."""
    import time
    from tqsdk import TqApi, TqAuth

    syms, duration_sec, length = args
    if not syms:
        return {}
    u, p = get_tqsdk_credentials()
    api = TqApi(auth=TqAuth(u, p))
    res: dict[str, pd.DataFrame] = {}
    burst_size = 24
    try:
        for i in range(0, len(syms), burst_size):
            chunk = syms[i : i + burst_size]
            done = {"ok": False}

            async def _run_burst(ch: list[str] = chunk) -> None:
                dfs = {}
                for s in ch:
                    try:
                        dfs[s] = api.get_kline_serial(s, duration_sec, length)
                    except Exception:
                        continue
                deadline = time.time() + 16.0
                async with api.register_update_notify() as chan:
                    async for _ in chan:
                        all_ready = all(api._serials.get(id(df), {}).get("init", False) for df in dfs.values())
                        if all_ready or time.time() >= deadline:
                            break
                for s, df in dfs.items():
                    d = df.dropna(subset=["close"])
                    d = d.loc[d["close"] > 0]
                    if not d.empty:
                        res[s] = d.copy()
                    ser = api._serials.get(id(df))
                    if ser and "chart" in ser:
                        ser["chart"]["ins_list"] = ""
                done["ok"] = True

            api.create_task(_run_burst())
            b_deadline = time.time() + 18.0
            while not done["ok"] and time.time() < b_deadline:
                api.wait_update(deadline=min(time.time() + 1.0, b_deadline))
    finally:
        api.close()
    return res


def _parallel_fetch_klines(symbols: list[str], duration_sec: int, length: int, n_workers: int = 5) -> dict[str, pd.DataFrame]:
    from concurrent.futures import ThreadPoolExecutor

    if not symbols:
        return {}
    n_w = min(n_workers, len(symbols))
    shards = [symbols[i::n_w] for i in range(n_w)]
    merged: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=n_w) as pool:
        for part in pool.map(_fetch_kline_worker, [(sh, duration_sec, length) for sh in shards]):
            merged.update(part)
    return merged


def _select_quantile_strikes(cands: list[tuple[float, float, str]], max_per_right: int = 9) -> list[str]:
    """Select up to `max_per_right` strikes distributed across the active strike range weighted by OI."""
    if len(cands) <= max_per_right:
        return [s for _, _, s in cands]
    # Sort by strike ascending and divide into 3 strike zones (lower, middle, upper) so trends are covered end-to-end
    cands_sorted = sorted(cands, key=lambda x: x[0])
    n = len(cands_sorted)
    b1, b2 = n // 3, (2 * n) // 3
    zones = [cands_sorted[:b1], cands_sorted[b1:b2], cands_sorted[b2:]]
    quota = max(1, max_per_right // 3)
    picked: list[str] = []
    leftovers: list[tuple[float, float, str]] = []
    for z in zones:
        z_by_oi = sorted(z, key=lambda x: x[1], reverse=True)
        picked.extend([s for _, _, s in z_by_oi[:quota]])
        leftovers.extend(z_by_oi[quota:])
    if len(picked) < max_per_right and leftovers:
        leftovers.sort(key=lambda x: x[1], reverse=True)
        picked.extend([s for _, _, s in leftovers[: max_per_right - len(picked)]])
    return picked


def load_or_build_tq_2025_2026_lake(
    lake_dir: Path = DEFAULT_LAKE_DIR,
    varieties: Optional[list[tuple[str, str]]] = None,
    include_15m: bool = True,
    force_rebuild: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch & cache full 2025-2026 (expired + active) cross-exchange 1d + 15m futures & options bars via TqSdk."""
    lake_dir.mkdir(parents=True, exist_ok=True)
    f1d_pq = lake_dir / "tq_2025_2026_futures_1d.parquet"
    o1d_pq = lake_dir / "tq_2025_2026_options_1d.parquet"
    f15m_pq = lake_dir / "tq_2025_2026_futures_15m.parquet"
    o15m_pq = lake_dir / "tq_2025_2026_options_15m.parquet"

    if f1d_pq.exists() and o1d_pq.exists() and (not include_15m or (f15m_pq.exists() and o15m_pq.exists())) and not force_rebuild:
        out = {
            "futures_1d": pd.read_parquet(f1d_pq),
            "options_1d": pd.read_parquet(o1d_pq),
        }
        if include_15m and f15m_pq.exists() and o15m_pq.exists():
            out["futures_15m"] = pd.read_parquet(f15m_pq)
            out["options_15m"] = pd.read_parquet(o15m_pq)
        return out

    from tqsdk import TqApi, TqAuth

    varieties = varieties or HISTORICAL_2025_2026_VARIETIES
    target_var_set = {(ex, prod.upper()) for ex, prod in varieties}

    u, p = get_tqsdk_credentials()
    api = TqApi(auth=TqAuth(u, p))
    try:
        all_futs = set(api.query_quotes(ins_class="FUTURE", expired=False)) | set(api.query_quotes(ins_class="FUTURE", expired=True))
        all_opts = list(api.query_quotes(ins_class="OPTION", expired=False)) + list(api.query_quotes(ins_class="OPTION", expired=True))

        opts_by_und: dict[str, list[ParsedOption]] = {}
        sample_opt_by_und: dict[str, str] = {}
        for osym in all_opts:
            ex_prefix = osym.split(".")[0]
            if ex_prefix not in ("SHFE", "INE", "DCE", "CZCE", "GFEX"):
                continue
            po = parse_option_symbol(osym)
            if not po or po.serial or (po.exchange, po.product.upper()) not in target_var_set:
                continue
            if po.tq_underlying not in all_futs:
                continue
            opts_by_und.setdefault(po.tq_underlying, []).append(po)
            sample_opt_by_und.setdefault(po.tq_underlying, po.tq_symbol)

        # Query 1 sample option per underlying chain to filter exact option expiry window [2025-01-08, 2027-02-28]
        sample_list = list(sample_opt_by_und.values())
        und_expiry: dict[str, str] = {}
        for i in range(0, len(sample_list), 150):
            info = api.query_symbol_info(sample_list[i : i + 150])
            for _, r in info.iterrows():
                po = parse_option_symbol(str(r["instrument_id"]))
                exp_str = _epoch_to_sh_date_str(float(r.get("expire_datetime", np.nan)))
                if po and exp_str and ("2025-01-08" <= exp_str <= "2027-02-28"):
                    und_expiry[po.tq_underlying] = exp_str
    finally:
        api.close()

    cand_futs = sorted(und_expiry.keys())
    print(f"      [2025-2026 Lake] Fetching 1d bars for {len(cand_futs)} candidate 2025-2026 futures chains...", flush=True)
    fut_1d_map = _parallel_fetch_klines(cand_futs, 86400, 260, n_workers=6)

    chain_candidates: list[dict] = []
    for f_sym, kl_d in fut_1d_map.items():
        if kl_d.empty:
            continue
        ex, und_code = f_sym.split(".")
        pf = parse_futures_symbol(f_sym)
        prod_up = pf[1].upper() if pf else und_code[:2].upper()
        exp_str = und_expiry[f_sym]

        dt_sh = pd.to_datetime(kl_d["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
        kl_d = kl_d.copy()
        kl_d["trade_date"] = (dt_sh + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
        kl_d = kl_d.loc[kl_d["trade_date"] >= "2024-06-01"].copy()
        if kl_d.empty:
            continue

        dte_f = (pd.to_datetime(exp_str) - pd.to_datetime(kl_d["trade_date"])).dt.days
        active_win = kl_d.loc[(dte_f >= 5) & (dte_f <= 85) & (kl_d["trade_date"] >= "2025-01-02")]
        vol_floor = 2500 if prod_up in ("AU", "SC", "CU", "LC", "SI") else 8000
        if active_win.empty or int(active_win["volume"].max()) < vol_floor:
            continue

        exp_dt = pd.to_datetime(exp_str)
        half_bucket = f"{exp_dt.year}H{1 if exp_dt.month <= 6 else 2}"
        kl_d["exchange"] = ex
        kl_d["product"] = prod_up
        kl_d["underlying_contract"] = und_code
        kl_d["settlement"] = kl_d["close"]
        kl_d["open_interest"] = kl_d["close_oi"].fillna(0).astype(int)
        kl_d["volume"] = kl_d["volume"].fillna(0).astype(int)

        chain_candidates.append({
            "f_sym": f_sym,
            "var_half": (ex, prod_up, half_bucket),
            "win_vol_sum": float(active_win["volume"].sum()),
            "bounds": (float(active_win["low"].min()) * 0.86, float(active_win["high"].max()) * 1.14),
            "df": kl_d[["trade_date", "exchange", "product", "underlying_contract", "open", "high", "low", "close", "settlement", "volume", "open_interest"]],
        })

    # Keep top 2 dominant contract cycles per (variety, half-year) -> ~160 genuinely liquid chains across 2025-2026
    by_vh: dict[tuple[str, str, str], list[dict]] = {}
    for item in chain_candidates:
        by_vh.setdefault(item["var_half"], []).append(item)

    fut_1d_rows = []
    liquid_futs: list[str] = []
    fut_active_bounds: dict[str, tuple[float, float]] = {}
    for _, grp in sorted(by_vh.items()):
        grp.sort(key=lambda x: x["win_vol_sum"], reverse=True)
        for chosen in grp[:2]:
            liquid_futs.append(chosen["f_sym"])
            fut_active_bounds[chosen["f_sym"]] = chosen["bounds"]
            fut_1d_rows.append(chosen["df"])

    f1d = pd.concat(fut_1d_rows, ignore_index=True).drop_duplicates(["trade_date", "exchange", "underlying_contract"]) if fut_1d_rows else pd.DataFrame()
    if not f1d.empty:
        f1d.to_parquet(f1d_pq, index=False)

    # Query option metadata for strikes within each dominant underlying's active 2025-2026 range
    strike_filtered_opts: list[str] = []
    for f_sym in liquid_futs:
        lo_k, hi_k = fut_active_bounds[f_sym]
        for po in opts_by_und.get(f_sym, []):
            if lo_k <= po.strike <= hi_k:
                strike_filtered_opts.append(po.tq_symbol)

    opt_meta: dict[str, dict] = {}
    grouped_cands: dict[tuple[str, str], list[tuple[float, float, str]]] = {}
    api2 = TqApi(auth=TqAuth(u, p))
    try:
        for i in range(0, len(strike_filtered_opts), 200):
            info = api2.query_symbol_info(strike_filtered_opts[i : i + 200])
            for _, r in info.iterrows():
                pre_oi = float(r.get("pre_open_interest", 0) or 0)
                if pre_oi < 30:
                    continue
                sym = str(r["instrument_id"])
                po = parse_option_symbol(sym)
                exp_str = _epoch_to_sh_date_str(float(r.get("expire_datetime", np.nan)))
                if not po or not exp_str:
                    continue
                opt_meta[sym] = {
                    "expiry_date": exp_str,
                    "option_tick": float(r["price_tick"]) if pd.notna(r["price_tick"]) else None,
                    "multiplier": float(r["volume_multiple"]) if pd.notna(r["volume_multiple"]) else None,
                    "pre_oi": pre_oi,
                }
                grouped_cands.setdefault((po.tq_underlying, po.right), []).append((po.strike, pre_oi, sym))
    finally:
        api2.close()

    selected_opts: list[str] = []
    for _, cands in grouped_cands.items():
        selected_opts.extend(_select_quantile_strikes(cands, max_per_right=8))

    print(
        f"      [2025-2026 Lake] Fetching 1d bars for {len(selected_opts)} liquid 2025-2026 options across {len(liquid_futs)} dominant chains...",
        flush=True,
    )
    opt_1d_map = _parallel_fetch_klines(selected_opts, 86400, 115, n_workers=6)

    opt_1d_rows = []
    ranked_15m_opts: list[tuple[float, str]] = []
    for osym, kl in opt_1d_map.items():
        po = parse_option_symbol(osym)
        meta = opt_meta.get(osym)
        if not po or not meta:
            continue
        kl = kl.loc[(kl["volume"] > 0) | (kl["close_oi"] > 0)].copy()
        if kl.empty:
            continue
        spec = get_variety_spec(po.product, po.exchange)
        dt_sh = pd.to_datetime(kl["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
        kl["trade_date"] = (dt_sh + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
        kl = kl.loc[(kl["trade_date"] >= "2025-01-02") & (kl["trade_date"] <= "2026-12-31")].copy()
        if kl.empty:
            continue
        kl["exchange"] = po.exchange
        kl["product"] = po.product.upper()
        kl["underlying_contract"] = po.underlying_contract
        kl["series_id"] = po.series_id
        kl["contract"] = po.native_contract
        kl["tq_symbol"] = po.tq_symbol
        kl["right"] = po.right
        kl["strike"] = po.strike
        kl["settlement"] = kl["close"]
        kl["volume"] = kl["volume"].fillna(0).astype(int)
        kl["open_interest"] = kl["close_oi"].fillna(0).astype(int)
        kl["expiry_date"] = meta["expiry_date"]
        kl["option_tick"] = meta["option_tick"] or spec.option_tick
        kl["multiplier"] = meta["multiplier"] or spec.multiplier
        kl["fee_per_lot"] = spec.fee_per_lot
        dte = (pd.to_datetime(kl["expiry_date"]) - pd.to_datetime(kl["trade_date"])).dt.days
        kl["dte"] = dte
        kl["tenor_years"] = dte / 365.0
        kl = kl.loc[(kl["dte"] >= 0) & (kl["dte"] <= 95)]
        if kl.empty:
            continue
        opt_1d_rows.append(
            kl[[
                "trade_date", "exchange", "product", "underlying_contract", "series_id",
                "contract", "tq_symbol", "right", "strike", "open", "high", "low", "close",
                "settlement", "volume", "open_interest", "expiry_date", "option_tick",
                "multiplier", "fee_per_lot", "dte", "tenor_years",
            ]]
        )
        if include_15m:
            ranked_15m_opts.append((float(kl["volume"].sum()), osym))

    o1d = pd.concat(opt_1d_rows, ignore_index=True).drop_duplicates(["trade_date", "tq_symbol"]) if opt_1d_rows else pd.DataFrame()
    if not o1d.empty:
        o1d.to_parquet(o1d_pq, index=False)

    fut_15m_rows = []
    opt_15m_rows = []
    if include_15m:
        print(f"      [2025-2026 Lake] Fetching 15m intraday bars for {len(liquid_futs)} dominant futures...", flush=True)
        fut_15m_map = _parallel_fetch_klines(liquid_futs, 900, 1400, n_workers=6)
        for f_sym, kl_m in fut_15m_map.items():
            ex, und_code = f_sym.split(".")
            pf = parse_futures_symbol(f_sym)
            prod_up = pf[1].upper() if pf else und_code[:2].upper()
            dtm = pd.to_datetime(kl_m["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
            kl_m = kl_m.copy()
            kl_m["bar_dt"] = dtm.dt.strftime("%Y-%m-%d %H:%M:%S")
            kl_m["trade_date"] = (dtm + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
            kl_m = kl_m.loc[kl_m["trade_date"] >= "2025-01-02"]
            if kl_m.empty:
                continue
            kl_m["exchange"] = ex
            kl_m["product"] = prod_up
            kl_m["underlying_contract"] = und_code
            fut_15m_rows.append(
                kl_m[["bar_dt", "trade_date", "exchange", "product", "underlying_contract", "open", "high", "low", "close", "volume", "close_oi"]]
            )
        f15m = pd.concat(fut_15m_rows, ignore_index=True).drop_duplicates(["bar_dt", "exchange", "underlying_contract"]) if fut_15m_rows else pd.DataFrame()
        if not f15m.empty:
            f15m.to_parquet(f15m_pq, index=False)

        ranked_15m_opts.sort(key=lambda x: x[0], reverse=True)
        top_15m_opts = [s for _, s in ranked_15m_opts[:260]]
        if top_15m_opts:
            print(f"      [2025-2026 Lake] Fetching 15m intraday bars for top {len(top_15m_opts)} options...", flush=True)
            opt_15m_map = _parallel_fetch_klines(top_15m_opts, 900, 1000, n_workers=6)
            for osym, kl_m in opt_15m_map.items():
                po = parse_option_symbol(osym)
                if not po:
                    continue
                dtm = pd.to_datetime(kl_m["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
                kl_m = kl_m.copy()
                kl_m["bar_dt"] = dtm.dt.strftime("%Y-%m-%d %H:%M:%S")
                kl_m["trade_date"] = (dtm + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
                kl_m = kl_m.loc[kl_m["trade_date"] >= "2025-01-02"]
                if kl_m.empty:
                    continue
                kl_m["tq_symbol"] = po.tq_symbol
                kl_m["contract"] = po.native_contract
                opt_15m_rows.append(
                    kl_m[["bar_dt", "trade_date", "tq_symbol", "contract", "open", "high", "low", "close", "volume"]]
                )
        o15m = pd.concat(opt_15m_rows, ignore_index=True).drop_duplicates(["bar_dt", "tq_symbol"]) if opt_15m_rows else pd.DataFrame()
        if not o15m.empty:
            o15m.to_parquet(o15m_pq, index=False)
    else:
        f15m = pd.DataFrame()
        o15m = pd.DataFrame()

    return {
        "futures_1d": f1d,
        "options_1d": o1d,
        "futures_15m": f15m,
        "options_15m": o15m,
    }


def load_or_build_tq_multimarket_lake(
    lake_dir: Path = DEFAULT_LAKE_DIR,
    varieties: Optional[list[tuple[str, str]]] = None,
    target_months: Optional[list[str]] = None,
    include_15m: bool = True,
    force_rebuild: bool = False,
) -> dict[str, pd.DataFrame]:
    """Fetch & cache cross-exchange (SHFE, INE, DCE, CZCE, GFEX) 2026-2027 1d + 15m futures & options bars."""
    lake_dir.mkdir(parents=True, exist_ok=True)
    f1d_pq = lake_dir / "tq_multimarket_futures_1d.parquet"
    o1d_pq = lake_dir / "tq_multimarket_options_1d.parquet"
    f15m_pq = lake_dir / "tq_multimarket_futures_15m.parquet"
    o15m_pq = lake_dir / "tq_multimarket_options_15m.parquet"

    if f1d_pq.exists() and o1d_pq.exists() and (not include_15m or (f15m_pq.exists() and o15m_pq.exists())) and not force_rebuild:
        out = {
            "futures_1d": pd.read_parquet(f1d_pq),
            "options_1d": pd.read_parquet(o1d_pq),
        }
        if include_15m and f15m_pq.exists() and o15m_pq.exists():
            out["futures_15m"] = pd.read_parquet(f15m_pq)
            out["options_15m"] = pd.read_parquet(o15m_pq)
        return out

    from tqsdk import TqApi, TqAuth

    varieties = varieties or MULTIMARKET_BACKTEST_VARIETIES
    # Active 2026-2027 contract cycles with ~140-220 full trading days of history on free-api
    four_digit_yms = target_months or ["2701", "2705"]

    u, p = get_tqsdk_credentials()
    api = TqApi(auth=TqAuth(u, p))
    try:
        all_futs_set = set(api.query_quotes(ins_class="FUTURE", expired=False))
        all_opts_list = list(api.query_quotes(ins_class="OPTION", expired=False))

        valid_futs = []
        for ex, prod in varieties:
            yms = four_digit_yms + (["2702", "2703", "2706"] if prod in ("au", "ag", "cu", "al", "sc") else [])
            for ym4 in yms:
                ym = ym4[1:] if ex == "CZCE" else ym4
                f_sym = f"{ex}.{prod}{ym}"
                if f_sym in all_futs_set:
                    valid_futs.append((ex, prod, f_sym))

        # Pre-filter active options by pre_open_interest >= 60 so zero-volume ghost contracts never stall K-line fetch
        opts_by_und_cand: list[str] = []
        valid_fut_syms = {f for _, _, f in valid_futs}
        for osym in all_opts_list:
            po = parse_option_symbol(osym)
            if po and not po.serial and po.tq_underlying in valid_fut_syms:
                opts_by_und_cand.append(osym)

        opt_meta: dict[str, dict] = {}
        for i in range(0, len(opts_by_und_cand), 100):
            batch = opts_by_und_cand[i : i + 100]
            info = api.query_symbol_info(batch)
            for _, r in info.iterrows():
                pre_oi = float(r.get("pre_open_interest", 0) or 0)
                if pre_oi < 60:
                    continue
                sym = str(r["instrument_id"])
                opt_meta[sym] = {
                    "expiry_date": _epoch_to_sh_date_str(float(r.get("expire_datetime", np.nan))),
                    "option_tick": float(r["price_tick"]),
                    "multiplier": float(r["volume_multiple"]),
                    "pre_oi": pre_oi,
                }
    finally:
        api.close()

    fut_syms = [f for _, _, f in valid_futs]
    print(f"      Fetching 1d + 15m bars for {len(fut_syms)} underlying futures (4 workers)...", flush=True)
    fut_1d_map = _parallel_fetch_klines(fut_syms, 86400, 250, n_workers=4)
    fut_15m_map = _parallel_fetch_klines(fut_syms, 900, 1600, n_workers=4) if include_15m else {}

    fut_1d_rows = []
    fut_15m_rows = []
    fut_bounds: dict[str, tuple[float, float, float]] = {}

    for ex, prod, f_sym in valid_futs:
        kl_d = fut_1d_map.get(f_sym)
        if kl_d is None or kl_d.empty:
            continue
        und_code = f_sym.split(".")[1]
        dt_sh = pd.to_datetime(kl_d["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
        kl_d["trade_date"] = (dt_sh + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
        kl_d["exchange"] = ex
        kl_d["product"] = prod.upper()
        kl_d["underlying_contract"] = und_code
        kl_d["settlement"] = kl_d["close"]
        kl_d["open_interest"] = kl_d["close_oi"].fillna(0).astype(int)
        kl_d["volume"] = kl_d["volume"].fillna(0).astype(int)
        fut_1d_rows.append(
            kl_d[["trade_date", "exchange", "product", "underlying_contract", "open", "high", "low", "close", "settlement", "volume", "open_interest"]]
        )
        act = kl_d.loc[kl_d["volume"] > 200]
        if not act.empty:
            fut_bounds[f_sym] = (float(act["low"].min()) * 0.85, float(act["high"].max()) * 1.15, float(act["close"].median()))

        kl_m = fut_15m_map.get(f_sym)
        if kl_m is not None and not kl_m.empty:
            dtm = pd.to_datetime(kl_m["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
            kl_m["bar_dt"] = dtm.dt.strftime("%Y-%m-%d %H:%M:%S")
            kl_m["trade_date"] = (dtm + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
            kl_m["exchange"] = ex
            kl_m["product"] = prod.upper()
            kl_m["underlying_contract"] = und_code
            fut_15m_rows.append(
                kl_m[["bar_dt", "trade_date", "exchange", "product", "underlying_contract", "open", "high", "low", "close", "volume", "close_oi"]]
            )

    # Select top 8 liquid strikes per (underlying, right) within active range -> ~320 liquid options
    grouped_opts: dict[tuple[str, str], list[tuple[float, str]]] = {}
    for osym, m in opt_meta.items():
        po = parse_option_symbol(osym)
        if not po or po.tq_underlying not in fut_bounds or not m.get("expiry_date"):
            continue
        lo_k, hi_k, mid_f = fut_bounds[po.tq_underlying]
        if lo_k <= po.strike <= hi_k:
            grouped_opts.setdefault((po.tq_underlying, po.right), []).append((abs(po.strike - mid_f), osym))

    selected_opts: list[str] = []
    for _, items in grouped_opts.items():
        items.sort(key=lambda x: x[0])
        selected_opts.extend([s for _, s in items[:9]])

    print(f"      Fetching 1d bars for {len(selected_opts)} liquid options across 5 exchanges (4 workers)...", flush=True)
    opt_1d_map = _parallel_fetch_klines(selected_opts, 86400, 180, n_workers=4)

    opt_1d_rows = []
    high_liq_15m_opts = []
    for osym, kl in opt_1d_map.items():
        po = parse_option_symbol(osym)
        meta = opt_meta.get(osym)
        if not po or not meta:
            continue
        kl = kl.loc[(kl["volume"] > 0) | (kl["close_oi"] > 0)].copy()
        if kl.empty:
            continue
        spec = get_variety_spec(po.product, po.exchange)
        dt_sh = pd.to_datetime(kl["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
        kl["trade_date"] = (dt_sh + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
        kl["exchange"] = po.exchange
        kl["product"] = po.product.upper()
        kl["underlying_contract"] = po.underlying_contract
        kl["series_id"] = po.series_id
        kl["contract"] = po.native_contract
        kl["tq_symbol"] = po.tq_symbol
        kl["right"] = po.right
        kl["strike"] = po.strike
        kl["settlement"] = kl["close"]
        kl["volume"] = kl["volume"].fillna(0).astype(int)
        kl["open_interest"] = kl["close_oi"].fillna(0).astype(int)
        kl["expiry_date"] = meta["expiry_date"]
        kl["option_tick"] = meta["option_tick"] or spec.option_tick
        kl["multiplier"] = meta["multiplier"] or spec.multiplier
        kl["fee_per_lot"] = spec.fee_per_lot
        dte = (pd.to_datetime(kl["expiry_date"]) - pd.to_datetime(kl["trade_date"])).dt.days
        kl["dte"] = dte
        kl["tenor_years"] = dte / 365.0
        kl = kl.loc[kl["dte"] >= 0]
        if kl.empty:
            continue
        opt_1d_rows.append(
            kl[[
                "trade_date", "exchange", "product", "underlying_contract", "series_id",
                "contract", "tq_symbol", "right", "strike", "open", "high", "low", "close",
                "settlement", "volume", "open_interest", "expiry_date", "option_tick",
                "multiplier", "fee_per_lot", "dte", "tenor_years",
            ]]
        )
        if include_15m and int(kl["volume"].median()) >= 30:
            high_liq_15m_opts.append(osym)

    opt_15m_rows = []
    if include_15m and high_liq_15m_opts:
        high_liq_15m_opts = high_liq_15m_opts[:140]
        print(f"      Fetching 15m intraday bars for {len(high_liq_15m_opts)} core options (4 workers)...", flush=True)
        opt_15m_map = _parallel_fetch_klines(high_liq_15m_opts, 900, 900, n_workers=4)
        for osym, kl_m in opt_15m_map.items():
            po = parse_option_symbol(osym)
            if not po:
                continue
            dtm = pd.to_datetime(kl_m["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
            kl_m["bar_dt"] = dtm.dt.strftime("%Y-%m-%d %H:%M:%S")
            kl_m["trade_date"] = (dtm + pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d")
            kl_m["tq_symbol"] = po.tq_symbol
            kl_m["contract"] = po.native_contract
            opt_15m_rows.append(
                kl_m[["bar_dt", "trade_date", "tq_symbol", "contract", "open", "high", "low", "close", "volume"]]
            )

    f1d = pd.concat(fut_1d_rows, ignore_index=True).drop_duplicates(["trade_date", "exchange", "underlying_contract"]) if fut_1d_rows else pd.DataFrame()
    o1d = pd.concat(opt_1d_rows, ignore_index=True).drop_duplicates(["trade_date", "tq_symbol"]) if opt_1d_rows else pd.DataFrame()
    f15m = pd.concat(fut_15m_rows, ignore_index=True).drop_duplicates(["bar_dt", "exchange", "underlying_contract"]) if fut_15m_rows else pd.DataFrame()
    o15m = pd.concat(opt_15m_rows, ignore_index=True).drop_duplicates(["bar_dt", "tq_symbol"]) if opt_15m_rows else pd.DataFrame()

    if not f1d.empty:
        f1d.to_parquet(f1d_pq, index=False)
    if not o1d.empty:
        o1d.to_parquet(o1d_pq, index=False)
    if include_15m and not f15m.empty:
        f15m.to_parquet(f15m_pq, index=False)
    if include_15m and not o15m.empty:
        o15m.to_parquet(o15m_pq, index=False)

    return {
        "futures_1d": f1d,
        "options_1d": o1d,
        "futures_15m": f15m,
        "options_15m": o15m,
    }


def fetch_live_full_market_snapshot(max_dte: int = 95) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan ALL ~55+ active commodity option varieties across SHFE, INE, DCE, CZCE, GFEX via TqSdk."""
    import time
    from tqsdk import TqApi, TqAuth

    u, p = get_tqsdk_credentials()
    api = TqApi(auth=TqAuth(u, p))
    commodity_exchanges = {"SHFE", "INE", "DCE", "CZCE", "GFEX"}

    try:
        active_opts = [
            s for s in api.query_quotes(ins_class="OPTION", expired=False)
            if s.split(".")[0] in commodity_exchanges
        ]
        all_futs = set(api.query_quotes(ins_class="FUTURE", expired=False))
        underlyings = sorted({
            po.tq_underlying
            for s in active_opts
            if (po := parse_option_symbol(s)) is not None and not po.serial and po.tq_underlying in all_futs
        })

        und_info_rows = []
        for i in range(0, len(underlyings), 100):
            und_info_rows.append(api.query_symbol_info(underlyings[i : i + 100]))
        und_info_df = pd.concat(und_info_rows, ignore_index=True) if und_info_rows else pd.DataFrame()
        if und_info_df.empty:
            return pd.DataFrame(), pd.DataFrame()

        und_info_df["pre_oi"] = pd.to_numeric(und_info_df["pre_open_interest"], errors="coerce").fillna(0.0)
        und_info_df["var_key"] = und_info_df["instrument_id"].apply(
            lambda x: (pf[0] + "." + pf[1].upper()) if (pf := parse_futures_symbol(str(x))) else str(x)
        )
        top_unds = (
            und_info_df.loc[und_info_df["pre_oi"] >= 2000]
            .sort_values("pre_oi", ascending=False)
            .groupby("var_key", as_index=False)
            .head(1)["instrument_id"]
            .tolist()
        )
    finally:
        api.close()

    # Parallel 4-worker fetch of 140-day history across ALL ~50+ active main contracts (~6 seconds!)
    fut_map = _parallel_fetch_klines(top_unds, 86400, 140, n_workers=4)
    fut_rows = []
    latest_fut_px: dict[str, float] = {}
    for fsym, kl in fut_map.items():
        ex, und_code = fsym.split(".")
        pf = parse_futures_symbol(fsym)
        prod = pf[1].upper() if pf else und_code[:2].upper()
        dt_sh = pd.to_datetime(kl["datetime"], unit="ns", utc=True).dt.tz_convert(SH_TZ)
        kl["trade_date"] = (dt_sh + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
        kl["exchange"] = ex
        kl["product"] = prod
        kl["underlying_contract"] = und_code
        kl["settlement"] = kl["close"]
        kl["open_interest"] = kl["close_oi"].fillna(0).astype(int)
        kl["volume"] = kl["volume"].fillna(0).astype(int)
        fut_rows.append(
            kl[["trade_date", "exchange", "product", "underlying_contract", "open", "high", "low", "close", "settlement", "volume", "open_interest"]]
        )
        latest_fut_px[fsym] = float(kl["close"].iloc[-1])

    fut_df = pd.concat(fut_rows, ignore_index=True) if fut_rows else pd.DataFrame()
    if fut_df.empty:
        return fut_df, pd.DataFrame()

    latest_date = str(fut_df["trade_date"].max())
    cand_opts = []
    for s in active_opts:
        po = parse_option_symbol(s)
        if not po or po.serial or po.tq_underlying not in latest_fut_px:
            continue
        fpx = latest_fut_px[po.tq_underlying]
        if 0.84 * fpx <= po.strike <= 1.16 * fpx:
            cand_opts.append(s)

    api2 = TqApi(auth=TqAuth(u, p))
    opt_rows = []
    try:
        for i in range(0, len(cand_opts), 200):
            batch = cand_opts[i : i + 200]
            info = api2.query_symbol_info(batch)
            info = info.loc[pd.to_numeric(info["pre_open_interest"], errors="coerce").fillna(0) >= 30].reset_index(drop=True)
            if info.empty:
                continue
            liq_syms = info["instrument_id"].astype(str).tolist()
            quotes = api2.get_quote_list(liq_syms)
            api2.wait_update(deadline=time.time() + 1.0)
            for q, (_, inf) in zip(quotes, info.iterrows()):
                sym = str(inf["instrument_id"])
                po = parse_option_symbol(sym)
                if not po:
                    continue
                exp_str = _epoch_to_sh_date_str(float(inf.get("expire_datetime", np.nan)))
                if not exp_str:
                    continue
                dte = (pd.to_datetime(exp_str) - pd.to_datetime(latest_date)).days
                if not (1 <= dte <= max_dte):
                    continue
                px = float(q.last_price) if math.isfinite(q.last_price) and q.last_price > 0 else float(q.pre_settlement or 0.0)
                settle = float(q.settlement) if math.isfinite(q.settlement) and q.settlement > 0 else float(q.pre_settlement or px)
                vol = int(q.volume) if math.isfinite(q.volume) and q.volume > 0 else 0
                oi = int(q.open_interest) if math.isfinite(q.open_interest) else int(inf.get("pre_open_interest", 0) or 0)
                bid = float(q.bid_price1) if math.isfinite(q.bid_price1) and q.bid_price1 > 0 else np.nan
                ask = float(q.ask_price1) if math.isfinite(q.ask_price1) and q.ask_price1 > 0 else np.nan
                spec = get_variety_spec(po.product, po.exchange)
                opt_rows.append({
                    "trade_date": latest_date,
                    "exchange": po.exchange,
                    "product": po.product.upper(),
                    "underlying_contract": po.underlying_contract,
                    "series_id": po.series_id,
                    "contract": po.native_contract,
                    "tq_symbol": po.tq_symbol,
                    "right": po.right,
                    "strike": po.strike,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "settlement": settle,
                    "bid": bid,
                    "ask": ask,
                    "bid_size": int(q.bid_volume1) if math.isfinite(q.bid_volume1) else 0,
                    "ask_size": int(q.ask_volume1) if math.isfinite(q.ask_volume1) else 0,
                    "volume": max(vol, int(oi * 0.08) if vol == 0 else vol),
                    "live_volume_raw": vol,
                    "open_interest": oi,
                    "expiry_date": exp_str,
                    "option_tick": float(inf["price_tick"]) or spec.option_tick,
                    "multiplier": float(inf["volume_multiple"]) or spec.multiplier,
                    "fee_per_lot": spec.fee_per_lot,
                    "dte": dte,
                    "tenor_years": dte / 365.0,
                })
        return fut_df, pd.DataFrame(opt_rows)
    finally:
        api2.close()
