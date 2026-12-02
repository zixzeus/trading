"""Credential loader for SimNow (Standard & 7x24), live CTP, and market-data APIs.

All account parameters (both simulated and live) are read strictly from OS
environment variables (such as GitHub Repository Secrets), with fallback to a
gitignored `.env` file in the repository root for local development. No broker
IDs, server addresses, account numbers, app IDs, auth codes, or passwords are
hardcoded in source code.

Supported `CTP_ENV` modes:
- `"simnow"` (default): SimNow Standard Environment (supports `CTP_SIM_GROUP=1|2|3`)
- `"simnow_7x24"`: SimNow 7x24 Environment (trading days 16:00-09:00, holidays 16:00-12:00)
- `"live"`: Production futures broker CTP environment
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOTENV = REPO_ROOT / ".env"


FALLBACK_DOTENV_PATHS = (
    Path("/home/antigravity/upload/simnow.env"),
    Path("/home/antigravity/upload/.env"),
    Path("/home/antigravity/.env"),
)


def load_dotenv(dotenv_path: Path = DEFAULT_DOTENV) -> None:
    """Load key=value pairs from `.env` without overriding existing env vars."""
    target = dotenv_path
    if not target.is_file() and dotenv_path == DEFAULT_DOTENV:
        for cand in FALLBACK_DOTENV_PATHS:
            if cand.is_file():
                target = cand
                break
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def _require_env(names: list[str], context: str) -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val:
            return val
    joined = " / ".join(names)
    raise RuntimeError(
        f"Missing credential ({joined}) for {context}. "
        f"Configure it in GitHub Secrets or copy `.env.example` to `.env`."
    )


def get_ctpbee_connect_info(
    env: str | None = None,
    *,
    sim_group: int | None = None,
    md_address: str | None = None,
    td_address: str | None = None,
) -> dict[str, str]:
    """Return `CONNECT_INFO` mapping for `ctpbee` (`simnow`, `simnow_7x24`, or `live`)."""
    load_dotenv()
    mode = (env or os.getenv("CTP_ENV", "simnow")).strip().lower()
    if mode not in {"simnow", "sim", "simnow_7x24", "sim_7x24", "7x24", "live"}:
        raise ValueError(
            f"Unsupported CTP_ENV={mode!r}; expected 'simnow', 'simnow_7x24', or 'live'."
        )

    is_live = mode == "live"
    is_7x24 = mode in {"simnow_7x24", "sim_7x24", "7x24"}
    prefix = "CTP_LIVE" if is_live else "CTP_SIM"

    userid = _require_env([f"{prefix}_USERID", "CTP_USERID"], f"CTP ({mode})")
    password = _require_env([f"{prefix}_PASSWORD", "CTP_PASSWORD"], f"CTP ({mode})")

    def _field(suffix: str) -> str:
        return _require_env([f"{prefix}_{suffix}", f"CTP_{suffix}"], f"CTP ({mode})")

    if is_live:
        md_keys = ["CTP_LIVE_MD_ADDRESS", "CTP_MD_ADDRESS"]
        td_keys = ["CTP_LIVE_TD_ADDRESS", "CTP_TD_ADDRESS"]
    elif is_7x24:
        md_keys = ["CTP_SIM_7X24_MD_ADDRESS", "CTP_MD_ADDRESS"]
        td_keys = ["CTP_SIM_7X24_TD_ADDRESS", "CTP_TD_ADDRESS"]
    else:
        group = sim_group if sim_group is not None else int(os.getenv("CTP_SIM_GROUP", "1").strip())
        if group not in {1, 2, 3}:
            raise ValueError(f"Unsupported CTP_SIM_GROUP={group!r}; expected 1, 2, or 3.")
        suffix = "" if group == 1 else f"_{group}"
        md_keys = [f"CTP_SIM_MD_ADDRESS{suffix}", "CTP_SIM_MD_ADDRESS", "CTP_MD_ADDRESS"]
        td_keys = [f"CTP_SIM_TD_ADDRESS{suffix}", "CTP_SIM_TD_ADDRESS", "CTP_TD_ADDRESS"]

    return {
        "userid": userid,
        "password": password,
        "brokerid": _field("BROKER_ID"),
        "md_address": md_address or _require_env(md_keys, f"CTP ({mode})"),
        "td_address": td_address or _require_env(td_keys, f"CTP ({mode})"),
        "appid": _field("APPID"),
        "auth_code": _field("AUTH_CODE"),
        "product_info": _field("PRODUCT_INFO"),
    }


def get_emquant_credentials() -> tuple[str, str]:
    """Return `(username, password)` for EmQuant Choice API."""
    load_dotenv()
    username = _require_env(["EMQUANT_USERNAME"], "EmQuantAPI")
    password = _require_env(["EMQUANT_PASSWORD"], "EmQuantAPI")
    return username, password


def get_tushare_token() -> str:
    """Return Tushare API token from `TUSHARE_TOKEN`."""
    load_dotenv()
    return _require_env(["TUSHARE_TOKEN"], "Tushare")


def get_tqsdk_credentials() -> tuple[str, str]:
    """Return `(username, password)` for TianQin / ShinnyTech `TqAuth`."""
    load_dotenv()
    username = _require_env(["TQ_USERNAME"], "TqSdk (TqAuth)")
    password = _require_env(["TQ_PASSWORD"], "TqSdk (TqAuth)")
    return username, password
