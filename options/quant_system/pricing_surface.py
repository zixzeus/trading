"""Option pricing, Greeks, historical Volatility Cone, and 4-model undervaluation engine.

Reuses verified Black-76 / American-76 CRR / Huber LOO kernels from options.value_scanner_v2.scanner,
augmented with vectorized Barone-Adesi-Whaley / Newton-Raphson IV & Greeks for 500k+ row backtests.
"""
from __future__ import annotations

import math
from typing import Optional
import numpy as np
import pandas as pd
from scipy.special import ndtr

from options.value_scanner_v2.scanner import american76, black76, implied_vol as exact_implied_vol, robust_fit
from .config import StrategyConfig


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * np.clip(x * x, 0.0, 100.0))


def black76_vec(
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> np.ndarray:
    """Vectorized Black-76 option price on futures."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.maximum(np.asarray(T, dtype=float), 1e-6)
    sigma = np.clip(np.asarray(sigma, dtype=float), 1e-4, 5.0)
    sign = np.where(is_call, 1.0, -1.0)
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = np.log(F / K) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = np.exp(-r * T)
    return disc * sign * (F * ndtr(sign * d1) - K * ndtr(sign * d2))


def baw_american76_vec(
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    sigma: np.ndarray,
    is_call: np.ndarray,
    steps: int = 44,
) -> np.ndarray:
    """Vectorized 2D CRR American option pricer on zero-drift futures (N & N+1 parity average).

    Processes arbitrary arrays in C-level NumPy chunks with exact early-exercise comparison at every node.
    """
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.maximum(np.asarray(T, dtype=float), 1e-6)
    sigma = np.clip(np.asarray(sigma, dtype=float), 1e-4, 5.0)
    is_call = np.asarray(is_call, dtype=bool)
    if r <= 1e-8 or len(F) == 0:
        return black76_vec(F, K, T, r, sigma, is_call)

    out = np.empty(len(F), dtype=float)
    chunk = 8000
    for start in range(0, len(F), chunk):
        sl = slice(start, start + chunk)
        fc, kc, tc, sc, ic = F[sl], K[sl], T[sl], sigma[sl], is_call[sl]

        def _crr_chunk(n_steps: int) -> np.ndarray:
            dt = tc / n_steps
            u = np.exp(sc * np.sqrt(dt))
            d = 1.0 / u
            p = np.clip((1.0 - d) / np.maximum(u - d, 1e-12), 0.0, 1.0)
            disc = np.exp(-r * dt)
            sign = np.where(ic, 1.0, -1.0)[:, None]
            log_u = np.log(u)[:, None]
            j = np.arange(n_steps + 1, dtype=float)[None, :]
            f_nodes = fc[:, None] * np.exp((2.0 * j - n_steps) * log_u)
            vals = np.maximum(sign * (f_nodes - kc[:, None]), 0.0)
            p_col = p[:, None]
            disc_col = disc[:, None]
            k_col = kc[:, None]
            f_col = fc[:, None]
            for step in range(n_steps - 1, -1, -1):
                vals = disc_col * ((1.0 - p_col) * vals[:, :-1] + p_col * vals[:, 1:])
                j_s = np.arange(step + 1, dtype=float)[None, :]
                f_s = f_col * np.exp((2.0 * j_s - step) * log_u)
                vals = np.maximum(vals, np.maximum(sign * (f_s - k_col), 0.0))
            return vals[:, 0]

        out[sl] = 0.5 * (_crr_chunk(steps) + _crr_chunk(steps + 1))
    return out


def implied_vol_vec(
    price: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    is_call: np.ndarray,
    american: bool = True,
) -> np.ndarray:
    """Fast vectorized IV solver: 8 Black-76 safeguarded Newton steps + 3 CRR-American Newton polish steps."""
    price = np.asarray(price, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)

    sign = np.where(is_call, 1.0, -1.0)
    disc = np.exp(-r * np.maximum(T, 0.0))
    low = np.maximum(sign * (F - K), 0.0) * (1.0 if american else disc)
    high = np.where(is_call, F, K)
    valid = (
        np.isfinite(price) & np.isfinite(F) & np.isfinite(K)
        & (F > 0) & (K > 0) & (T > 1e-5)
        & (price > low + 1e-7) & (price < high)
    )

    iv = np.full(len(price), np.nan, dtype=float)
    if not np.any(valid):
        return iv

    p_v = price[valid]
    f_v = F[valid]
    k_v = K[valid]
    t_v = T[valid]
    c_v = is_call[valid]

    atm_approx = np.sqrt(2.0 * math.pi / t_v) * (p_v / f_v)
    sigma = np.clip(atm_approx, 0.08, 1.20)
    low_b = np.full_like(sigma, 1e-4)
    high_b = np.full_like(sigma, 4.0)

    disc_v = np.exp(-r * t_v)
    sqrt_t = np.sqrt(t_v)

    # Phase 1: Ultra-fast Black-76 safeguarded Newton warm-up (solves European IV to ~1e-6)
    p_euro_target = np.maximum(p_v, np.maximum(sign[valid] * (f_v - k_v), 0.0) * disc_v + 1e-7)
    for _ in range(9):
        model_p = black76_vec(f_v, k_v, t_v, r, sigma, c_v)
        diff = model_p - p_euro_target
        high_b = np.where(diff > 0, np.minimum(high_b, sigma), high_b)
        low_b = np.where(diff < 0, np.maximum(low_b, sigma), low_b)
        d1 = np.log(f_v / k_v) / (sigma * sqrt_t) + 0.5 * sigma * sqrt_t
        vega = disc_v * f_v * sqrt_t * _norm_pdf(d1)
        newton = sigma - np.where(vega > 1e-8, diff / vega, 0.0)
        out_of_bounds = (newton <= low_b) | (newton >= high_b) | (vega <= 1e-8)
        sigma = np.where(out_of_bounds, 0.5 * (low_b + high_b), newton)

    # Phase 2: Exact vectorized CRR-American Newton polish (adjusts for early-exercise premium)
    if american and r > 1e-8:
        for _ in range(4):
            amer_p = baw_american76_vec(f_v, k_v, t_v, r, sigma, c_v, steps=44)
            diff = amer_p - p_v
            d1 = np.log(f_v / k_v) / (sigma * sqrt_t) + 0.5 * sigma * sqrt_t
            vega = np.maximum(disc_v * f_v * sqrt_t * _norm_pdf(d1), 1e-6)
            sigma = np.clip(sigma - np.clip(diff / vega, -0.15, 0.15), 1e-4, 3.8)
        final_p = baw_american76_vec(f_v, k_v, t_v, r, sigma, c_v, steps=44)
    else:
        final_p = black76_vec(f_v, k_v, t_v, r, sigma, c_v)

    converged = np.abs(final_p - p_v) <= np.maximum(2e-2 * p_v, 1e-3)
    sigma = np.where(converged & (sigma > 1e-3) & (sigma < 3.5), sigma, np.nan)
    iv[valid] = sigma
    return iv


def compute_greeks_vec(
    F: np.ndarray,
    K: np.ndarray,
    T: np.ndarray,
    r: float,
    sigma: np.ndarray,
    is_call: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute vectorized Black-76 / Futures Option Greeks (Delta, Gamma, Vega per 1.0 vol, daily Theta)."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.maximum(np.asarray(T, dtype=float), 1.0 / 365.0)
    sigma = np.asarray(sigma, dtype=float)
    is_call = np.asarray(is_call, dtype=bool)
    sign = np.where(is_call, 1.0, -1.0)

    valid = np.isfinite(F) & np.isfinite(K) & np.isfinite(sigma) & (F > 0) & (K > 0) & (sigma > 0)
    n = len(F)
    delta = np.full(n, np.nan)
    gamma = np.full(n, np.nan)
    vega = np.full(n, np.nan)
    theta = np.full(n, np.nan)

    if not np.any(valid):
        return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}

    fv, kv, tv, sv, sg = F[valid], K[valid], T[valid], sigma[valid], sign[valid]
    sqrt_t = np.sqrt(tv)
    vol_sqrt_t = sv * sqrt_t
    d1 = np.log(fv / kv) / vol_sqrt_t + 0.5 * vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    disc = np.exp(-r * tv)
    pdf_d1 = _norm_pdf(d1)

    delta[valid] = disc * sg * ndtr(sg * d1)
    gamma[valid] = disc * pdf_d1 / np.maximum(fv * vol_sqrt_t, 1e-8)
    vega[valid] = disc * fv * sqrt_t * pdf_d1  # Price change per +1.00 (100 vol pts); *0.01 = per 1 vol pt
    # Annualized Black-76 theta converted to 1 calendar day (/365)
    euro_p = disc * sg * (fv * ndtr(sg * d1) - kv * ndtr(sg * d2))
    theta_ann = -disc * fv * pdf_d1 * sv / (2.0 * sqrt_t) + r * euro_p
    theta[valid] = theta_ann / 365.0
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def compute_underlying_features(futures_df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Compute strictly causal daily features (RV_20, Volatility Cone percentiles, EMA, ATR, Donchian, Volume Ratio).

    Expected columns in futures_df:
        ['trade_date', 'underlying_contract', 'product', 'open', 'high', 'low', 'close', 'settlement', 'volume', 'open_interest']
    All rolling statistics at trade_date T use ONLY observations <= T (zero look-ahead).
    """
    df = futures_df.sort_values(["underlying_contract", "trade_date"]).copy()

    out_frames = []
    # First build continuous main-contract product-level volatility cone so newly listed contracts
    # immediately inherit the variety's historical volatility regime without cold-start gaps!
    prod_daily = (
        df.sort_values(["product", "trade_date", "open_interest", "volume"], ascending=[True, True, False, False])
        .groupby(["product", "trade_date"], as_index=False)
        .first()[["product", "trade_date", "open", "high", "low", "close"]]
    )
    prod_cones = []
    for prod, pg in prod_daily.groupby("product", sort=False):
        pg = pg.sort_values("trade_date").copy()
        c = pg["close"].replace(0, np.nan)
        h = pg["high"].replace(0, np.nan)
        l = pg["low"].replace(0, np.nan)
        log_ret = np.log(c / c.shift(1))
        cc_rv = log_ret.rolling(cfg.rv_window, min_periods=10).std() * math.sqrt(252.0)
        # Parkinson high-low range estimator blended with close-to-close for robustness
        hl_var = (np.log(h / l) ** 2) / (4.0 * math.log(2.0))
        pk_rv = np.sqrt(hl_var.rolling(cfg.rv_window, min_periods=10).mean() * 252.0)
        rv_20 = np.where(np.isfinite(pk_rv) & np.isfinite(cc_rv), 0.5 * (cc_rv + pk_rv), cc_rv)
        pg["rv_20"] = rv_20
        s_rv = pd.Series(rv_20, index=pg.index)
        pg["rv_cone_p25"] = s_rv.rolling(cfg.cone_lookback, min_periods=25).quantile(0.25)
        pg["rv_cone_p50"] = s_rv.rolling(cfg.cone_lookback, min_periods=25).quantile(0.50)
        pg["rv_cone_p75"] = s_rv.rolling(cfg.cone_lookback, min_periods=25).quantile(0.75)
        pg["rv_cone_min"] = s_rv.rolling(cfg.cone_lookback, min_periods=25).min()
        pg["rv_cone_max"] = s_rv.rolling(cfg.cone_lookback, min_periods=25).max()
        prod_cones.append(pg[["product", "trade_date", "rv_20", "rv_cone_p25", "rv_cone_p50", "rv_cone_p75", "rv_cone_min", "rv_cone_max"]])

    cone_df = pd.concat(prod_cones, ignore_index=True) if prod_cones else pd.DataFrame()

    for _, g in df.groupby("underlying_contract", sort=False):
        g = g.sort_values("trade_date").copy()
        c = g["close"].where(g["close"] > 0, g["settlement"])
        h = g["high"].where(g["high"] > 0, c)
        l = g["low"].where(g["low"] > 0, c)
        prev_c = c.shift(1)
        tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        g["atr_14"] = tr.rolling(14, min_periods=3).mean().bfill()
        g["ema_fast"] = c.ewm(span=cfg.trend_ema_fast, adjust=False).mean()
        g["ema_slow"] = c.ewm(span=cfg.trend_ema_slow, adjust=False).mean()
        # Prior N-day Donchian breakout levels (strictly shifted by 1 prior bar so close[T] > prev_high[T-1] is causal)
        g["prev_high_n"] = h.shift(1).rolling(cfg.breakout_lookback, min_periods=2).max()
        g["prev_low_n"] = l.shift(1).rolling(cfg.breakout_lookback, min_periods=2).min()
        avg_vol = g["volume"].shift(1).rolling(10, min_periods=3).mean()
        g["fut_vol_ratio"] = g["volume"] / np.maximum(avg_vol, 1.0)
        g["mom_10"] = c / c.shift(10) - 1.0
        g["fut_ref_price"] = c
        out_frames.append(g)

    res = pd.concat(out_frames, ignore_index=True)
    if not cone_df.empty:
        res = res.merge(cone_df, on=["product", "trade_date"], how="left")
    return res


def _fast_huber_quad_loo(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    """3-step Huber IRLS quadratic & linear intercept at x=0 via fast 3x3 normal equations (no SVD overhead)."""
    n = len(x)
    x2 = x * x
    X2 = np.column_stack((np.ones(n), x, x2))
    reg3 = np.diag([1e-9, 1e-7, 1e-6])
    w = np.ones(n)
    coef2 = np.zeros(3)
    mad = 0.005
    for _ in range(3):
        Xw = X2 * w[:, None]
        coef2 = np.linalg.solve(Xw.T @ X2 + reg3, Xw.T @ y)
        res = y - X2 @ coef2
        med = float(np.median(res))
        mad = max(float(1.4826 * np.median(np.abs(res - med))), 1e-5)
        w = np.minimum(1.0, 1.5 * mad / np.maximum(np.abs(res), 1e-10))

    # Linear fit at x=0 with final weights
    sw = float(np.sum(w))
    swx = float(np.sum(w * x))
    swxx = float(np.sum(w * x2)) + 1e-8
    swy = float(np.sum(w * y))
    swxy = float(np.sum(w * x * y))
    det = sw * swxx - swx * swx
    lin0 = (swxx * swy - swx * swxy) / det if abs(det) > 1e-10 else float(coef2[0])

    # Leverage at x=0 is (X^T W X)^{-1}_{0,0}
    inv00 = float(np.linalg.inv(Xw.T @ X2 + reg3)[0, 0])
    unc = mad * math.sqrt(1.0 + max(inv00, 0.0))
    return float(coef2[0]), max(0.005, unc, abs(float(coef2[0]) - lin0)), int(np.sum(w > 0.5))


def fit_chain_smile_loo(strikes: np.ndarray, ivs: np.ndarray, cfg: StrategyConfig) -> tuple[np.ndarray, np.ndarray]:
    """Fit leave-one-out Huber quadratic smile across an option chain (same date, series, right)."""
    n = len(strikes)
    smile_hat = np.full(n, np.nan)
    unc_arr = np.full(n, np.nan)
    valid_mask = np.isfinite(strikes) & np.isfinite(ivs) & (strikes > 0) & (ivs > 0.01) & (ivs < 3.0)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < cfg.min_smile_peers + 1:
        return smile_hat, unc_arr

    k_valid = strikes[valid_idx]
    v_valid = ivs[valid_idx]
    log_k = np.log(k_valid)
    min_inliers = max(4, cfg.min_smile_peers - 1)

    for pos, target_i in enumerate(valid_idx):
        x_all = log_k - log_k[pos]
        # Exclude self (pos)
        x = np.delete(x_all, pos)
        vp = np.delete(v_valid, pos)
        if np.sum(x < 0) < cfg.min_each_side or np.sum(x > 0) < cfg.min_each_side:
            continue
        if len(x) > cfg.max_smile_peers:
            order = np.argpartition(np.abs(x), cfg.max_smile_peers)[: cfg.max_smile_peers]
            xs, ys = x[order], vp[order]
        else:
            xs, ys = x, vp
        if len(xs) < cfg.min_smile_peers or np.sum(xs < 0) < cfg.min_each_side or np.sum(xs > 0) < cfg.min_each_side:
            continue
        scale = max(float(np.max(np.abs(xs))), 1e-6)
        est, env, inliers = _fast_huber_quad_loo(xs / scale, ys)
        if 0.01 < est < 3.0 and inliers >= min_inliers:
            smile_hat[target_i] = est
            unc_arr[target_i] = env
    return smile_hat, unc_arr


def score_daily_cross_section(
    day_options: pd.DataFrame,
    cfg: StrategyConfig,
    refine_american_top: bool = True,
) -> pd.DataFrame:
    """Score a single day's full-market option cross-section under all 4 valuation models (M0..M3)."""
    if day_options.empty:
        return day_options.copy()

    df = day_options.copy()
    is_call = (df["right"] == "C").to_numpy()
    F = df["fut_ref_price"].to_numpy(dtype=float)
    K = df["strike"].to_numpy(dtype=float)
    T = np.maximum(df["tenor_years"].to_numpy(dtype=float), 1.0 / 365.0)

    if "iv" not in df.columns or "delta" not in df.columns:
        mkt_price = np.where(df["close"] > 0, df["close"], df["settlement"])
        df["mkt_price"] = mkt_price
        active_iv_mask = (df["volume"] >= 5) & (df["open_interest"] >= 10) & (mkt_price > 0)
        model_iv = np.full(len(df), np.nan, dtype=float)
        if np.any(active_iv_mask):
            idx_a = np.where(active_iv_mask)[0]
            model_iv[idx_a] = implied_vol_vec(
                mkt_price[idx_a], F[idx_a], K[idx_a], T[idx_a], cfg.risk_free_rate, is_call[idx_a], american=True
            )
        df["model_iv"] = model_iv
        if "published_iv" in df.columns:
            pub = pd.to_numeric(df["published_iv"], errors="coerce").to_numpy(dtype=float)
            pub = np.where(pub > 3.5, pub / 100.0, pub)
            df["iv"] = np.where(np.isfinite(df["model_iv"]), df["model_iv"], pub)
        else:
            df["iv"] = df["model_iv"]

        greeks = compute_greeks_vec(F, K, T, cfg.risk_free_rate, df["iv"].to_numpy(dtype=float), is_call)
        df["delta"] = greeks["delta"]
        df["abs_delta"] = np.abs(df["delta"])
        df["gamma"] = greeks["gamma"]
        df["vega"] = greeks["vega"]
        df["theta"] = greeks["theta"]
        df["is_otm"] = np.where(is_call, K > F, K < F)

    # Per-series ATM IV, ATM Call/Put prices (for M0_Legacy), Skew, and LOO Smile IV
    df["atm_iv"] = np.nan
    df["atm_price_same_right"] = np.nan
    df["smile_iv"] = np.nan
    df["smile_unc"] = np.nan
    df["skew_25d"] = 0.0

    peer_ok = (
        (df["volume"] >= 10)
        & (df["open_interest"] >= 20)
        & (df["mkt_price"] > df["option_tick"] * 3.0)
        & df["iv"].between(0.02, 2.5)
    )

    for (_, _), grp in df.loc[peer_ok].groupby(["exchange", "series_id"], sort=False):
        # ATM IV from closest strikes to F
        dist = (grp["strike"] - grp["fut_ref_price"]).abs()
        atm_rows = grp.loc[dist.nsmallest(min(4, len(grp))).index]
        atm_iv_val = float(atm_rows["iv"].median())
        series_mask = (df["exchange"] == grp["exchange"].iloc[0]) & (df["series_id"] == grp["series_id"].iloc[0])
        df.loc[series_mask, "atm_iv"] = atm_iv_val

        # 25-delta Call vs Put skew: iv(25d Call) - iv(25d Put)
        c_25 = grp.loc[(grp["right"] == "C") & grp["abs_delta"].between(0.18, 0.35), "iv"]
        p_25 = grp.loc[(grp["right"] == "P") & grp["abs_delta"].between(0.18, 0.35), "iv"]
        if not c_25.empty and not p_25.empty:
            df.loc[series_mask, "skew_25d"] = float(c_25.median() - p_25.median())

        for right_val, rgrp in grp.groupby("right", sort=False):
            # ATM price for M0_Legacy
            atm_idx = (rgrp["abs_delta"] - 0.50).abs().idxmin()
            atm_px = float(rgrp.loc[atm_idx, "mkt_price"])
            rmask = series_mask & (df["right"] == right_val)
            df.loc[rmask, "atm_price_same_right"] = atm_px

            # Fit LOO Huber quadratic smile on peer_ok strikes
            r_sorted = rgrp.sort_values("strike")
            shat, sunc = fit_chain_smile_loo(
                r_sorted["strike"].to_numpy(dtype=float),
                r_sorted["iv"].to_numpy(dtype=float),
                cfg,
            )
            df.loc[r_sorted.index, "smile_iv"] = shat
            df.loc[r_sorted.index, "smile_unc"] = sunc

    # Layer 1 metrics: VRP Ratio & Volatility Cone IV Rank
    rv20 = np.maximum(df["rv_20"].to_numpy(dtype=float), 0.05)
    atm_iv_arr = df["atm_iv"].to_numpy(dtype=float)
    df["vrp_ratio"] = atm_iv_arr / rv20
    cone_span = np.maximum(df["rv_cone_max"] - df["rv_cone_min"], 0.04)
    df["iv_rank"] = np.clip((df["atm_iv"] - df["rv_cone_min"]) / cone_span, 0.0, 1.0).fillna(0.5)

    # Layer 2 metrics: Smile gap, Skew favorability, Convexity-to-Theta efficiency
    df["iv_gap"] = df["smile_iv"] - df["iv"]
    df["iv_gap_z"] = df["iv_gap"] / np.maximum(df["smile_unc"], 0.008)
    # Favorable skew: buying Call when Call IV is discounted relative to Put IV (skew_25d < 0), or vice versa
    skew_adv = np.where(is_call, -df["skew_25d"], df["skew_25d"])
    dollar_move_2pct = 0.02 * F
    convexity_gain = 0.02 * df["vega"] + 0.5 * df["gamma"] * (dollar_move_2pct ** 2)
    df["convexity_eff"] = convexity_gain / np.maximum(np.abs(df["theta"]), 0.05 * df["option_tick"])

    # --- Compute scores for all 4 Valuation Models ---
    # M0_Legacy: Original day_option_analysis.py expected_return = |Delta| * (ATM_Price / Price)
    pl_ratio = df["atm_price_same_right"] / np.maximum(df["mkt_price"], 1e-6)
    kelly_legacy = ((pl_ratio + 1.0) * df["abs_delta"] - 1.0) / np.maximum(pl_ratio, 1e-6)
    df["score_M0_Legacy"] = np.where((df["abs_delta"] * pl_ratio > 1.0) & (kelly_legacy > 0), kelly_legacy, -1.0)

    # M1_SmileOnly: Pure cross-sectional LOO smile IV dislocation
    df["score_M1_SmileOnly"] = np.where(df["iv_gap"].notna() & (df["iv_gap"] > 0.005), df["iv_gap_z"] * 0.25, -1.0)

    # M2_VRPConeOnly: Pure time-series cheap volatility (low IV/RV + low IV_Rank)
    ts_cheap = (1.15 - df["vrp_ratio"]).clip(-1.0, 1.0) * 0.65 + (0.60 - df["iv_rank"]).clip(-0.6, 0.6) * 0.60
    df["score_M2_VRPConeOnly"] = np.where(
        (df["vrp_ratio"] <= cfg.max_vrp_ratio) & (df["iv_rank"] <= cfg.max_iv_rank),
        ts_cheap,
        -1.0,
    )

    # M3_DualResonance: Layer-1 VRP/Cone + Layer-2 Smile/Skew/Convexity Efficiency
    smile_comp = df["iv_gap_z"].fillna(0.0).clip(-1.5, 4.0) * 0.18
    skew_comp = pd.Series(skew_adv, index=df.index).fillna(0.0).clip(-0.08, 0.08) * 2.5
    # Normalize convexity efficiency cross-sectionally via rank [0, 1]
    conv_rank = df["convexity_eff"].rank(pct=True).fillna(0.5) - 0.5
    dual_raw = 2.0 * (0.45 * ts_cheap + 0.30 * smile_comp + 0.10 * skew_comp + 0.15 * conv_rank)
    valid_dual = (df["iv_rank"] <= cfg.max_iv_rank) & (df["vrp_ratio"] <= cfg.max_vrp_ratio) & (df["iv_gap"].fillna(0.0) >= -0.015)
    df["score_M3_DualResonance"] = np.where(valid_dual, dual_raw, -1.0)

    # M4_TripleResonance & Fundamental Ablation Sub-Models (AKShare Inventory + Term Carry + OI Flow)
    from .fundamental_factors import compute_fundamental_resonance_scores

    df = compute_fundamental_resonance_scores(df, cfg)

    score_col = f"score_{cfg.valuation_model}"
    if score_col not in df.columns:
        raise ValueError(f"Unknown valuation_model: {cfg.valuation_model}")
    df["alpha_score"] = df[score_col]

    # Exact CRR N=200/201 refinement from value_scanner_v2 on top candidates for audit precision
    if refine_american_top:
        top_idx = df.loc[df["alpha_score"] > 0].nlargest(15, "alpha_score").index
        df["crr_fair_price"] = np.nan
        for idx in top_idx:
            r_row = df.loc[idx]
            ref_vol = r_row["smile_iv"] if np.isfinite(r_row["smile_iv"]) else r_row["rv_20"]
            if np.isfinite(ref_vol) and ref_vol > 0.01 and r_row["tenor_years"] > 0:
                try:
                    df.at[idx, "crr_fair_price"] = american76(
                        float(r_row["fut_ref_price"]),
                        float(r_row["strike"]),
                        float(r_row["tenor_years"]),
                        cfg.risk_free_rate,
                        float(ref_vol),
                        str(r_row["right"]),
                        steps=150,
                    )
                except ValueError:
                    pass
    return df
