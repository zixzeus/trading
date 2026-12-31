"""AKShare (>= 1.20.73) Commodity Fundamental, Term-Structure Carry & Institutional Flow Engine.

Provides three strictly causal (zero-lookahead) fundamental & market-structure pillars for Chinese
commodity options across all 5 exchanges (SHFE / INE / DCE / CZCE / GFEX):

1. Registered Warehouse Receipts / Physical Inventory (`ak.futures_inventory_99` + `ak.futures_inventory_em`):
   - Destocking / low inventory tightness supports Call breakouts; inventory accumulation supports Put breakdowns.
   - Joined onto trading dates strictly via `pd.merge_asof(..., direction="backward")` (`report_date <= trade_date`).
2. Cross-Maturity Term-Structure Roll-Yield / Carry (`Backwardation` vs `Contango`):
   - Annualized near-vs-far futures log carry `ln(F_near / F_far) / delta_years` (plus live `futures_spot_sys` basis).
3. Institutional Open-Interest Build-Up (`增仓共振`) & Live Top-20 Member Positioning (`ak.futures_hold_pos_sina`):
   - Distinguishes genuine institutional position build-up (`oi_chg_5d > 0`) from hollow short-covering bounces.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_LAKE_DIR, StrategyConfig

# Strictly causal calendar-day windows & freshness guards for exchange registered warehouse receipts
INV_LOOKBACK_CAL_DAYS = 28        # ~20 trading days baseline
INV_LOOKBACK_TOLERANCE_DAYS = 17  # Baseline must fall in [t - 45d, t - 28d] (bridges holidays, never multi-month gaps)
INV_ZSCORE_WINDOW_DAYS = 90       # ~60 trading days (or ~13 weekly readings for SHFE 99qh history)
INV_ZSCORE_MIN_OBS = 8            # Minimum observations inside 90D window for Z-score
INV_ZERO_RESET_WINDOW_DAYS = 90   # Flag exchange delivery-month forced 0-reset sawtooth within trailing 90D
MAX_INV_STALENESS_DAYS = 14       # Never attach warehouse receipt data older than 14 calendar days
INV_CACHE_STALE_DAYS = 2          # Auto-refresh cached product when latest report_date lags target_date by >2 days
INV_REFRESH_COOLDOWN_SEC = 4 * 3600  # Avoid hammering upstream APIs repeatedly within 4 hours for unchanged varieties


# Exact Eastmoney (`ak.futures_inventory_em`) Chinese variety keys verified against akshare 1.20.73
AKSHARE_EM_SYMBOL_MAP: dict[str, str] = {
    "AU": "沪金",
    "AG": "沪银",
    "CU": "沪铜",
    "AL": "沪铝",
    "ZN": "沪锌",
    "PB": "沪铅",
    "NI": "镍",
    "SN": "锡",
    "AO": "氧化铝",
    "AD": "铸造铝合金",
    "RB": "螺纹钢",
    "HC": "热卷",
    "SS": "不锈钢",
    "RU": "橡胶",
    "BR": "丁二烯橡胶",
    "BU": "沥青",
    "FU": "燃油",
    "SP": "纸浆",
    "M": "豆粕",
    "Y": "豆油",
    "P": "棕榈",
    "A": "豆一",
    "B": "豆二",
    "C": "玉米",
    "CS": "玉米淀粉",
    "JD": "鸡蛋",
    "LH": "生猪",
    "I": "铁矿石",
    "PG": "液化石油气",
    "L": "聚乙烯",
    "V": "PVC",
    "PP": "聚丙烯",
    "EG": "乙二醇",
    "EB": "苯乙烯",
    "BZ": "纯苯",
    "SA": "纯碱",
    "FG": "玻璃",
    "MA": "甲醇",
    "TA": "PTA",
    "SH": "烧碱",
    "PX": "对二甲苯",
    "PF": "短纤",
    "PR": "瓶片",
    "UR": "尿素",
    "SF": "硅铁",
    "SM": "锰硅",
    "SR": "白糖",
    "CF": "郑棉",
    "OI": "菜油",
    "RM": "菜粕",
    "PK": "花生",
    "AP": "苹果",
    "CJ": "红枣",
    "LC": "碳酸锂",
    "SI": "工业硅",
    "PS": "多晶硅",
}

# 99qh (`ak.futures_inventory_99`) uses uppercase codes for CZCE/GFEX and lowercase for SHFE/INE/DCE
_UPPER_99_PRODUCTS = {
    "CF", "SR", "OI", "RM", "PR", "AP", "CJ", "PK", "TA", "MA", "FG", "ZC",
    "SF", "SM", "UR", "SA", "PF", "PX", "SH", "LC", "SI", "PS",
}

# 100ppi (`ak.futures_spot_sys`) Chinese commodity names for live spot-futures basis enrichment
AKSHARE_SPOT_SYS_MAP: dict[str, str] = {
    "CU": "铜",
    "AL": "铝",
    "ZN": "锌",
    "PB": "铅",
    "NI": "镍",
    "SN": "锡",
    "AU": "黄金",
    "AG": "白银",
    "RB": "螺纹钢",
    "HC": "热轧卷板",
    "SS": "不锈钢",
    "RU": "天然橡胶",
    "BU": "沥青",
    "SP": "纸浆",
    "M": "豆粕",
    "Y": "豆油",
    "P": "棕榈油",
    "C": "玉米",
    "I": "铁矿石",
    "L": "LLDPE",
    "V": "PVC",
    "PP": "PP",
    "EG": "乙二醇",
    "EB": "苯乙烯",
    "SA": "轻质纯碱",
    "FG": "玻璃",
    "MA": "甲醇",
    "TA": "PTA",
    "SR": "白糖",
    "CF": "皮棉",
    "OI": "菜籽油",
}

_CONTRACT_YM_RE = re.compile(r"^([A-Za-z]+)(\d{3,4})$")


def inspect_akshare_capabilities() -> dict[str, Any]:
    """Introspect installed AKShare (>= 1.20.73) built-in discovery tools (`search` / `interface_info`)."""
    try:
        import akshare as ak
    except ImportError:
        return {"installed": False, "version": None, "interfaces": {}}

    target_fns = [
        "futures_inventory_99",
        "futures_inventory_em",
        "futures_hold_pos_sina",
        "futures_spot_sys",
        "option_contract_info_ctp",
        "futures_fee_ctp",
    ]
    interfaces: dict[str, dict[str, Any]] = {}
    has_info = hasattr(ak, "interface_info")
    for fn in target_fns:
        if hasattr(ak, fn):
            meta = {"available": True}
            if has_info:
                try:
                    info = ak.interface_info(fn)
                    meta["desc"] = info.get("desc", "")
                    meta["outputs"] = [o.get("name") for o in info.get("outputs", [])]
                except Exception:
                    pass
            interfaces[fn] = meta
    return {
        "installed": True,
        "version": getattr(ak, "__version__", "unknown"),
        "has_builtin_search": bool(hasattr(ak, "search")),
        "has_interface_info": bool(has_info),
        "interfaces": interfaces,
    }


def _fetch_single_variety_inventory(product: str) -> pd.DataFrame:
    """Pull & merge multi-year `futures_inventory_99` + latest `futures_inventory_em` for one variety."""
    import akshare as ak

    prod_u = product.upper()
    code_99 = prod_u if prod_u in _UPPER_99_PRODUCTS else prod_u.lower()
    frames: list[pd.DataFrame] = []

    try:
        df99 = ak.futures_inventory_99(symbol=code_99)
        if df99 is not None and not df99.empty and "日期" in df99.columns and "库存" in df99.columns:
            sub99 = pd.DataFrame({
                "report_date": pd.to_datetime(df99["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                "inv_level": pd.to_numeric(df99["库存"], errors="coerce"),
                "source": "99qh",
            }).dropna(subset=["report_date", "inv_level"])
            frames.append(sub99)
    except Exception:
        pass

    em_name = AKSHARE_EM_SYMBOL_MAP.get(prod_u)
    if em_name:
        try:
            df_em = ak.futures_inventory_em(symbol=em_name)
            if df_em is not None and not df_em.empty and "日期" in df_em.columns and "库存" in df_em.columns:
                sub_em = pd.DataFrame({
                    "report_date": pd.to_datetime(df_em["日期"], errors="coerce").dt.strftime("%Y-%m-%d"),
                    "inv_level": pd.to_numeric(df_em["库存"], errors="coerce"),
                    "source": "eastmoney",
                }).dropna(subset=["report_date", "inv_level"])
                frames.append(sub_em)
        except Exception:
            pass

    if not frames:
        return pd.DataFrame(columns=["product", "report_date", "inv_level"])

    combined = pd.concat(frames, ignore_index=True)
    # Prefer eastmoney on overlapping recent dates if 99qh stopped updating, sorted chronologically
    combined["src_prio"] = np.where(combined["source"] == "eastmoney", 1, 0)
    combined = (
        combined.sort_values(["report_date", "src_prio"])
        .drop_duplicates(["report_date"], keep="last")
        .sort_values("report_date")
        .reset_index(drop=True)
    )
    combined["product"] = prod_u
    return combined[["product", "report_date", "inv_level"]]


def _load_inventory_refresh_meta(meta_path: Path) -> dict[str, float]:
    if not meta_path.exists():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).upper(): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    except Exception:
        pass
    return {}


def _save_inventory_refresh_meta(meta_path: Path, meta: dict[str, float]) -> None:
    try:
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    except Exception:
        pass


def load_or_build_akshare_inventory_lake(
    lake_dir: Path = DEFAULT_LAKE_DIR,
    products: Optional[Iterable[str]] = None,
    force_refresh: bool = False,
    target_date: Optional[str] = None,
    max_stale_days: int = INV_CACHE_STALE_DAYS,
    min_refresh_interval_sec: float = INV_REFRESH_COOLDOWN_SEC,
) -> pd.DataFrame:
    """Load or build cached daily registered warehouse receipt table (`akshare_inventory_1d.parquet`).

    When `target_date` is supplied (e.g. latest `trade_date` in live scans), any requested product whose
    cached `max(report_date)` lags `target_date` by more than `max_stale_days` is automatically refreshed
    from AKShare (subject to a per-product `min_refresh_interval_sec` cooldown to avoid redundant API hits).
    """
    lake_dir.mkdir(parents=True, exist_ok=True)
    pq_path = lake_dir / "akshare_inventory_1d.parquet"
    meta_path = lake_dir / "akshare_inventory_meta.json"

    req_prods = sorted({str(p).upper() for p in (products or AKSHARE_EM_SYMBOL_MAP.keys())})
    existing = pd.DataFrame(columns=["product", "report_date", "inv_level"])
    now_ts = time.time()
    refresh_meta = _load_inventory_refresh_meta(meta_path)

    if pq_path.exists() and not force_refresh:
        existing = pd.read_parquet(pq_path)
        if not existing.empty:
            existing["product"] = existing["product"].astype(str).str.upper()
            existing["report_date"] = existing["report_date"].astype(str)
            prod_max_dates = existing.groupby("product")["report_date"].max().to_dict()
        else:
            prod_max_dates = {}

        missing_prods = [p for p in req_prods if p not in prod_max_dates]
        stale_prods: list[str] = []
        if target_date:
            try:
                cutoff_str = (pd.to_datetime(target_date) - pd.Timedelta(days=int(max_stale_days))).strftime("%Y-%m-%d")
                for p in req_prods:
                    if p in prod_max_dates and str(prod_max_dates[p]) < cutoff_str:
                        last_chk = refresh_meta.get(p, 0.0)
                        if (now_ts - last_chk) >= float(min_refresh_interval_sec):
                            stale_prods.append(p)
            except Exception:
                stale_prods = []

        fetch_targets = sorted(set(missing_prods + stale_prods))
        if not fetch_targets:
            return existing
    else:
        fetch_targets = req_prods

    fetched: list[pd.DataFrame] = []
    if fetch_targets:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for df_p in pool.map(_fetch_single_variety_inventory, fetch_targets):
                if not df_p.empty:
                    fetched.append(df_p)
        for p in fetch_targets:
            refresh_meta[p] = now_ts
        _save_inventory_refresh_meta(meta_path, refresh_meta)

    if fetched:
        merged = pd.concat([existing] + fetched, ignore_index=True) if not existing.empty else pd.concat(fetched, ignore_index=True)
        merged["product"] = merged["product"].astype(str).str.upper()
        merged["report_date"] = merged["report_date"].astype(str)
        merged = (
            merged.drop_duplicates(["product", "report_date"], keep="last")
            .sort_values(["product", "report_date"])
            .reset_index(drop=True)
        )
        merged.to_parquet(pq_path, index=False)
        return merged
    return existing


def compute_causal_inventory_features(inv_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal calendar-aligned ~20TD (28D) relative change & ~60TD (90D) Z-score.

    Key robustness guarantees:
    1. Calendar-day `merge_asof` lookback (`[t - 45d, t - 28d]`) instead of raw row-count `shift(20)`,
       so weekly SHFE series, sparse DCE series, and multi-month upstream gaps never cross horizons.
    2. Calendar-day `90D` rolling Z-score window (`min_periods=8`) consistent across daily & weekly cadences.
    3. Strictly causal exchange delivery-month zero-reset filter (`inv_reliable=False` whenever warrants
       drop to <= 0 inside the trailing 90 calendar days, or baseline is missing/<=0), neutralizing
       forced monthly/quarterly warrant-cancellation sawtooths (e.g. DCE EB / CZCE PF, PK, SH, RM).
    """
    cols = ["product", "report_date", "inv_level", "inv_chg_20d", "inv_zscore_60d", "inv_reliable"]
    if inv_raw.empty:
        return pd.DataFrame(columns=cols)

    out_frames: list[pd.DataFrame] = []
    for prod, g in inv_raw.groupby("product", sort=False):
        g = g.copy()
        g["dt"] = pd.to_datetime(g["report_date"], errors="coerce")
        g["inv_level"] = pd.to_numeric(g["inv_level"], errors="coerce")
        g = (
            g.dropna(subset=["dt", "inv_level"])
            .sort_values("dt")
            .drop_duplicates(["dt"], keep="last")
            .reset_index(drop=True)
        )
        if g.empty:
            continue

        # 1. Strictly causal calendar-day ~20 trading-day (28D) baseline via backward as-of join
        left_q = pd.DataFrame({
            "orig_idx": g.index.to_numpy(),
            "target_past_dt": g["dt"] - pd.Timedelta(days=INV_LOOKBACK_CAL_DAYS),
        })
        right_ref = g[["dt", "inv_level"]].rename(columns={"dt": "past_dt", "inv_level": "lag_28d"})
        matched = pd.merge_asof(
            left_q.sort_values("target_past_dt"),
            right_ref.sort_values("past_dt"),
            left_on="target_past_dt",
            right_on="past_dt",
            direction="backward",
            tolerance=pd.Timedelta(days=INV_LOOKBACK_TOLERANCE_DAYS),
        ).sort_values("orig_idx")

        lvl = g["inv_level"].to_numpy(dtype=float)
        lag28 = pd.to_numeric(matched["lag_28d"], errors="coerce").to_numpy(dtype=float)

        # 2. Strictly causal calendar-day 90D Z-score & delivery-month zero-reset detector
        ts = pd.Series(lvl, index=g["dt"])
        roll_90d = ts.rolling(f"{INV_ZSCORE_WINDOW_DAYS}D", min_periods=INV_ZSCORE_MIN_OBS)
        rmean = roll_90d.mean().to_numpy(dtype=float)
        rstd = roll_90d.std(ddof=1).to_numpy(dtype=float)
        valid_std = np.isfinite(rstd) & (rstd > 1e-6)
        safe_std = np.where(valid_std, rstd, 1.0)
        raw_z60 = np.where(valid_std, (lvl - np.nan_to_num(rmean, nan=0.0)) / safe_std, 0.0)
        raw_z60 = np.clip(np.nan_to_num(raw_z60, nan=0.0), -3.0, 3.0)

        zero_cnt_90d = (
            (ts <= 0.0)
            .astype(float)
            .rolling(f"{INV_ZERO_RESET_WINDOW_DAYS}D", min_periods=1)
            .sum()
            .to_numpy(dtype=float)
        )

        # Reliable only when current > 0, valid calendar baseline > 0, and NO forced 0-reset in trailing 90D
        reliable = (lvl > 0.0) & np.isfinite(lag28) & (lag28 > 0.0) & (zero_cnt_90d == 0.0)

        denom = np.maximum(np.where(np.isfinite(lag28), lag28, 50.0), 50.0)
        raw_chg = np.where(reliable, (lvl - lag28) / denom, 0.0)
        g["inv_chg_20d"] = np.clip(np.nan_to_num(raw_chg, nan=0.0), -1.0, 1.0)
        g["inv_zscore_60d"] = np.where(reliable, raw_z60, 0.0)
        g["inv_reliable"] = reliable
        g["product"] = str(prod).upper()
        g["report_date"] = g["dt"].dt.strftime("%Y-%m-%d")
        out_frames.append(g[cols])

    return pd.concat(out_frames, ignore_index=True) if out_frames else pd.DataFrame(columns=cols)


def _delivery_year_month(underlying_contract: str, trade_date_str: str) -> Optional[int]:
    """Convert futures contract code (e.g. 'SA505', 'm2509', 'au2606') to integer months `year * 12 + month`."""
    m = _CONTRACT_YM_RE.match(str(underlying_contract).strip())
    if not m:
        return None
    digits = m.group(2)
    month = int(digits[-2:])
    if not (1 <= month <= 12):
        return None
    ref_year = int(str(trade_date_str)[:4])
    if len(digits) == 4:
        year = 2000 + int(digits[:2])
    else:
        # CZCE 3-digit contract (e.g. '505' in 2024/2025 -> 2025-05; '001' in 2029 -> 2030-01)
        y_last = int(digits[0])
        decade_base = (ref_year // 10) * 10
        year = decade_base + y_last
        if year < ref_year - 1:
            year += 10
    return year * 12 + month


def compute_term_structure_and_oi_factors(futures_1d: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal Term-Structure Roll-Yield (`carry_ann`) & Variety OI Flow (`oi_chg_5d`).

    Returns DataFrame keyed by `['product_upper', 'trade_date']` with columns:
        `['product_upper', 'trade_date', 'carry_ann', 'prod_oi', 'oi_chg_5d']`
    """
    if futures_1d.empty:
        return pd.DataFrame(columns=["product_upper", "trade_date", "carry_ann", "prod_oi", "oi_chg_5d"])

    df = futures_1d[["trade_date", "product", "underlying_contract", "close", "settlement", "volume", "open_interest"]].copy()
    df["product_upper"] = df["product"].astype(str).str.upper()
    df["px"] = np.where(df["close"] > 0, df["close"], df["settlement"])

    # Cache delivery month index per (underlying_contract, year_prefix) for speed
    df["year_prefix"] = df["trade_date"].astype(str).str.slice(0, 4)
    uniq_pairs = df[["underlying_contract", "year_prefix"]].drop_duplicates()
    ym_lookup = {
        (str(uc), str(yp)): _delivery_year_month(str(uc), str(yp))
        for uc, yp in uniq_pairs.itertuples(index=False, name=None)
    }
    df["ym_idx"] = [
        ym_lookup.get((str(uc), str(yp)))
        for uc, yp in zip(df["underlying_contract"], df["year_prefix"])
    ]

    # Aggregate total variety OI per (product_upper, trade_date)
    oi_daily = (
        df.groupby(["product_upper", "trade_date"], as_index=False)
        .agg(prod_oi=("open_interest", "sum"))
    )

    # Compute near-vs-far annualized log carry on liquid contracts
    liq = df.loc[
        df["ym_idx"].notna()
        & (df["px"] > 0)
        & ((df["open_interest"] >= 200) | (df["volume"] >= 50))
    ].sort_values(["product_upper", "trade_date", "ym_idx"])

    carry_rows: list[tuple[str, str, float]] = []
    for (prod_u, t_date), grp in liq.groupby(["product_upper", "trade_date"], sort=False):
        if len(grp) < 2:
            continue
        near = grp.iloc[0]
        later = grp.iloc[1:]
        # Choose most liquid deferred contract strictly later in delivery month
        far_idx = later["open_interest"].idxmax()
        far = later.loc[far_idx]
        dm = float(far["ym_idx"] - near["ym_idx"])
        if dm <= 0.5:
            continue
        dt_years = max(dm / 12.0, 1.0 / 12.0)
        raw_carry = float(np.log(float(near["px"]) / float(far["px"])) / dt_years)
        carry_rows.append((str(prod_u), str(t_date), float(np.clip(raw_carry, -0.80, 0.80))))

    carry_df = pd.DataFrame(carry_rows, columns=["product_upper", "trade_date", "carry_ann"])
    panel = oi_daily.merge(carry_df, on=["product_upper", "trade_date"], how="left")
    panel["carry_ann"] = pd.to_numeric(panel["carry_ann"], errors="coerce").fillna(0.0)

    out_frames: list[pd.DataFrame] = []
    for _, g in panel.groupby("product_upper", sort=False):
        g = g.sort_values("trade_date").copy()
        oi_prev5 = g["prod_oi"].shift(5)
        g["oi_chg_5d"] = ((g["prod_oi"] - oi_prev5) / np.maximum(oi_prev5, 100.0)).clip(-0.50, 0.50).fillna(0.0)
        # Smooth 3-day causal mean on carry_ann to suppress single-day illiquid near-expiry roll noise
        g["carry_ann"] = g["carry_ann"].rolling(3, min_periods=1).mean()
        out_frames.append(g[["product_upper", "trade_date", "carry_ann", "prod_oi", "oi_chg_5d"]])

    return pd.concat(out_frames, ignore_index=True) if out_frames else panel


def attach_causal_fundamental_features(
    futures_feat: pd.DataFrame,
    lake_dir: Path = DEFAULT_LAKE_DIR,
    use_akshare_network: bool = True,
) -> pd.DataFrame:
    """Attach strictly causal AKShare inventory + term-structure carry + OI flow columns to `futures_feat`.

    Guarantees ZERO look-ahead bias:
    - Warehouse receipts are joined via `pd.merge_asof(..., direction="backward")` (`report_date <= trade_date`).
    - Carry & OI changes use strictly causal historical observations (`<= trade_date`).
    """
    if futures_feat.empty:
        return futures_feat.copy()

    df = futures_feat.copy()
    df["product_upper"] = df["product"].astype(str).str.upper()

    # 1. Term-Structure Carry & Variety OI Flow
    ts_oi = compute_term_structure_and_oi_factors(df)
    df = df.merge(ts_oi, on=["product_upper", "trade_date"], how="left")
    df["carry_ann"] = df["carry_ann"].fillna(0.0)
    df["oi_chg_5d"] = df["oi_chg_5d"].fillna(0.0)

    # 2. AKShare Registered Warehouse Receipts / Inventory (backward as-of join with staleness guard)
    prods = sorted(df["product_upper"].unique())
    max_trade_date = str(df["trade_date"].astype(str).max())
    inv_pq = lake_dir / "akshare_inventory_1d.parquet"
    if use_akshare_network:
        try:
            inv_raw = load_or_build_akshare_inventory_lake(
                lake_dir=lake_dir,
                products=prods,
                force_refresh=False,
                target_date=max_trade_date,
            )
        except Exception:
            inv_raw = pd.read_parquet(inv_pq) if inv_pq.exists() else pd.DataFrame()
    elif inv_pq.exists():
        try:
            inv_raw = pd.read_parquet(inv_pq)
        except Exception:
            inv_raw = pd.DataFrame()
    else:
        inv_raw = pd.DataFrame()

    if not inv_raw.empty:
        inv_feat = compute_causal_inventory_features(inv_raw)
        inv_feat["inv_dt"] = pd.to_datetime(inv_feat["report_date"])
        df["trade_dt"] = pd.to_datetime(df["trade_date"])

        merged_parts: list[pd.DataFrame] = []
        inv_by_prod = {str(p).upper(): g.sort_values("inv_dt") for p, g in inv_feat.groupby("product", sort=False)}
        for prod_u, g_fut in df.groupby("product_upper", sort=False):
            g_sorted = g_fut.sort_values("trade_dt")
            g_inv = inv_by_prod.get(str(prod_u))
            if g_inv is not None and not g_inv.empty:
                joined = pd.merge_asof(
                    g_sorted,
                    g_inv[["inv_dt", "inv_level", "inv_chg_20d", "inv_zscore_60d", "inv_reliable"]],
                    left_on="trade_dt",
                    right_on="inv_dt",
                    direction="backward",
                    tolerance=pd.Timedelta(days=MAX_INV_STALENESS_DAYS),
                )
            else:
                joined = g_sorted.copy()
                joined["inv_level"] = np.nan
                joined["inv_chg_20d"] = 0.0
                joined["inv_zscore_60d"] = 0.0
                joined["inv_reliable"] = False
            merged_parts.append(joined)
        df = pd.concat(merged_parts, ignore_index=True)
        df = df.drop(columns=["trade_dt", "inv_dt"], errors="ignore")
    else:
        df["inv_level"] = np.nan
        df["inv_chg_20d"] = 0.0
        df["inv_zscore_60d"] = 0.0
        df["inv_reliable"] = False

    df["inv_reliable"] = df["inv_reliable"].fillna(False).astype(bool)
    df["inv_chg_20d"] = np.where(df["inv_reliable"], df["inv_chg_20d"].fillna(0.0), 0.0)
    df["inv_zscore_60d"] = np.where(df["inv_reliable"], df["inv_zscore_60d"].fillna(0.0), 0.0)
    return df.drop(columns=["product_upper"], errors="ignore")


def compute_fundamental_resonance_scores(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Populate directional fundamental resonance sub-scores and `score_M4*` valuation columns."""
    if df.empty:
        return df

    is_call = (df["right"] == "C").to_numpy()
    dir_sign = np.where(is_call, 1.0, -1.0)

    inv_lvl = pd.to_numeric(df.get("inv_level", np.nan), errors="coerce").to_numpy(dtype=float)
    inv_chg = pd.to_numeric(df.get("inv_chg_20d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    inv_z = pd.to_numeric(df.get("inv_zscore_60d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    carry = pd.to_numeric(df.get("carry_ann", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    oi_chg = pd.to_numeric(df.get("oi_chg_5d", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

    # 1. Inventory Tightness: destocking (<0) & low inventory Z-score (<0) favor Call (+1); pile-up favors Put (-1)
    if "inv_reliable" in df.columns:
        inv_rel = df["inv_reliable"].fillna(False).astype(bool).to_numpy()
    else:
        inv_rel = np.ones(len(df), dtype=bool)
    has_inv = np.isfinite(inv_lvl) & (inv_lvl > 0) & inv_rel
    raw_inv = -dir_sign * (0.65 * np.tanh(inv_chg / 0.15) + 0.35 * np.tanh(inv_z / 1.5))
    s_inv = np.where(has_inv, raw_inv, 0.0)

    # 2. Term-Structure Carry: Backwardation (carry > 0) favors Call (+1); Contango (carry < 0) favors Put (-1)
    s_carry = dir_sign * np.tanh(carry / 0.12)

    # 3. Institutional OI Build-Up: expanding variety OI (>0) confirms trend breakout conviction
    s_oi = np.tanh(oi_chg / 0.08)

    # Carry (55%) + Institutional OI Flow (30%) + Warehouse Receipt Tail Tightness (15%)
    fund_comp = 0.55 * s_carry + 0.30 * s_oi + 0.15 * s_inv

    df["fund_inv_score"] = np.round(s_inv, 4)
    df["fund_carry_score"] = np.round(s_carry, 4)
    df["fund_oi_score"] = np.round(s_oi, 4)
    df["fund_composite"] = np.round(fund_comp, 4)

    m3 = df["score_M3_DualResonance"].to_numpy(dtype=float)
    # Strict Cheap-IV Invariant: fundamentals NEVER rescue an overpriced option (m3 < min_composite_score);
    # they strictly filter anti-carry/squeeze traps and re-rank among genuinely undervalued options!
    floor = float(cfg.min_composite_score)
    strict_m3 = m3 >= floor
    w = float(cfg.fundamental_weight)

    df["score_M4a_InventoryOnly"] = np.where(strict_m3 & (s_inv >= -0.60), np.maximum(floor, m3 + 0.12 * s_inv), -1.0)
    df["score_M4b_CarryOnly"] = np.where(strict_m3 & (s_carry >= -0.45), np.maximum(floor, m3 + 0.15 * s_carry), -1.0)
    df["score_M4c_OIFlowOnly"] = np.where(strict_m3 & (s_oi >= -0.50), np.maximum(floor, m3 + 0.12 * s_oi), -1.0)
    df["score_M4_TripleResonance"] = np.where(
        strict_m3 & (fund_comp >= cfg.fundamental_veto_floor),
        np.maximum(floor, m3 + w * fund_comp),
        -1.0,
    )
    return df


def enrich_watchlist_with_live_akshare(records: list[dict], lake_dir: Path = DEFAULT_LAKE_DIR) -> list[dict]:
    """Attach live AKShare 1.20.73 Top-20 Member Positioning & Spot-Futures Basis to EOD Watchlist records."""
    if not records:
        return records
    try:
        import akshare as ak
    except ImportError:
        return records

    today_dt = datetime.now()
    today_iso = today_dt.strftime("%Y-%m-%d")
    today_compact = today_dt.strftime("%Y%m%d")
    req_prods = sorted({str(rec.get("product", "")).upper() for rec in records if rec.get("product")})

    inv_pq = lake_dir / "akshare_inventory_1d.parquet"
    latest_inv_by_prod: dict[str, dict[str, Any]] = {}
    try:
        inv_raw = load_or_build_akshare_inventory_lake(
            lake_dir=lake_dir,
            products=req_prods,
            force_refresh=False,
            target_date=today_iso,
        )
    except Exception:
        inv_raw = pd.read_parquet(inv_pq) if inv_pq.exists() else pd.DataFrame()

    if not inv_raw.empty:
        try:
            inv_feat = compute_causal_inventory_features(inv_raw)
            last_rows = inv_feat.sort_values("report_date").groupby("product", as_index=False).last()
            today_ts = pd.Timestamp(today_iso)
            for _, r in last_rows.iterrows():
                rep_dt = str(r["report_date"])
                age_days = int((today_ts - pd.Timestamp(rep_dt)).days)
                fresh = 0 <= age_days <= MAX_INV_STALENESS_DAYS
                reliable = bool(r["inv_reliable"]) and fresh
                latest_inv_by_prod[str(r["product"]).upper()] = {
                    "inv_level": float(r["inv_level"]),
                    "inv_report_date": rep_dt,
                    "inv_reliable": reliable,
                    "inv_stale": not fresh,
                    "inv_chg_20d_pct": round(float(r["inv_chg_20d"]) * 100.0, 2) if reliable else 0.0,
                }
        except Exception:
            pass

    spot_basis_cache: dict[str, Optional[float]] = {}
    top20_cache: dict[str, dict[str, Any]] = {}

    for rec in records:
        prod_u = str(rec.get("product", "")).upper()
        inv_info = latest_inv_by_prod.get(prod_u)
        if inv_info:
            rec["ak_inv_level"] = int(inv_info["inv_level"])
            rec["ak_inv_report_date"] = inv_info["inv_report_date"]
            rec["ak_inv_reliable"] = bool(inv_info["inv_reliable"])
            rec["ak_inv_chg_20d_pct"] = inv_info["inv_chg_20d_pct"]
            if inv_info["inv_stale"]:
                rec["ak_inv_note"] = "stale_over_14d"
            elif not inv_info["inv_reliable"]:
                rec["ak_inv_note"] = "exchange_warrant_zero_reset_filtered"

        # 1. Live Spot-Futures Basis Rate (`futures_spot_sys`)
        if prod_u not in spot_basis_cache:
            spot_name = AKSHARE_SPOT_SYS_MAP.get(prod_u)
            val_basis = None
            if spot_name:
                try:
                    s_df = ak.futures_spot_sys(symbol=spot_name, indicator="基差率")
                    if s_df is not None and not s_df.empty and "基差率" in s_df.columns:
                        val_basis = round(float(pd.to_numeric(s_df["基差率"], errors="coerce").dropna().iloc[-1]), 2)
                except Exception:
                    val_basis = None
            spot_basis_cache[prod_u] = val_basis
        if spot_basis_cache[prod_u] is not None:
            rec["ak_spot_basis_pct"] = spot_basis_cache[prod_u]

        # 2. Live Sina Top-20 Broker Long/Short Net Positioning (`futures_hold_pos_sina`)
        # Extract underlying contract native code (e.g., SHFE.au2702C680 -> au2702)
        from .symbol_mapper import parse_option_symbol

        po = parse_option_symbol(str(rec.get("tq_symbol", "")))
        und_code = po.underlying_contract if po else ""
        if und_code and und_code not in top20_cache:
            t20_info: dict[str, Any] = {}
            try:
                d_long = ak.futures_hold_pos_sina(symbol="多单持仓", contract=und_code, date=today_compact)
                d_short = ak.futures_hold_pos_sina(symbol="空单持仓", contract=und_code, date=today_compact)
                if d_long is not None and not d_long.empty and d_short is not None and not d_short.empty:
                    tot_l = float(pd.to_numeric(d_long.iloc[:, 2], errors="coerce").dropna().sum())
                    tot_s = float(pd.to_numeric(d_short.iloc[:, 2], errors="coerce").dropna().sum())
                    chg_l = float(pd.to_numeric(d_long.iloc[:, 3], errors="coerce").dropna().sum())
                    chg_s = float(pd.to_numeric(d_short.iloc[:, 3], errors="coerce").dropna().sum())
                    if (tot_l + tot_s) > 0:
                        t20_info = {
                            "ak_top20_long_short_ratio": round(tot_l / max(tot_s, 1.0), 3),
                            "ak_top20_net_chg": int(round(chg_l - chg_s)),
                        }
            except Exception:
                t20_info = {}
            top20_cache[und_code] = t20_info
        rec.update(top20_cache.get(und_code, {}))

    return records
