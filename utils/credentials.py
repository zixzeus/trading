"""Credential loader for simulated (SimNow), live CTP, and market-data APIs.

All account parameters (both simulated and live) are read strictly from OS
environment variables (such as GitHub Repository Secrets), with fallback to a
gitignored `.env` file in the repository root for local development. No broker
IDs, server addresses, account numbers, app IDs, auth codes, or passwords are
hardcoded in source code.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOTENV = REPO_ROOT / ".env"


def load_dotenv(dotenv_path: Path = DEFAULT_DOTENV) -> None:
    """Load key=value pairs from `.env` without overriding existing env vars."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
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


def _truthy_env(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def get_ctpbee_connect_info(
    env: str | None = None,
    *,
    use_alt_userid: bool = False,
    use_backup_front: bool | None = None,
    md_address: str | None = None,
    td_address: str | None = None,
) -> dict[str, str]:
    """Return `CONNECT_INFO` mapping for `ctpbee` (`simnow` or `live`)."""
    load_dotenv()
    mode = (env or os.getenv("CTP_ENV", "simnow")).strip().lower()
    if mode not in {"simnow", "sim", "live"}:
        raise ValueError(f"Unsupported CTP_ENV={mode!r}; expected 'simnow' or 'live'.")

    is_live = mode == "live"
    prefix = "CTP_LIVE" if is_live else "CTP_SIM"
    backup = _truthy_env("CTP_USE_BACKUP_FRONT") if use_backup_front is None else use_backup_front

    userid_keys = (
        [f"{prefix}_USERID_ALT", f"{prefix}_USERID", "CTP_USERID"]
        if use_alt_userid and not is_live
        else [f"{prefix}_USERID", "CTP_USERID"]
    )
    userid = _require_env(userid_keys, f"CTP ({mode})")
    password = _require_env([f"{prefix}_PASSWORD", "CTP_PASSWORD"], f"CTP ({mode})")

    def _field(suffix: str) -> str:
        return _require_env([f"{prefix}_{suffix}", f"CTP_{suffix}"], f"CTP ({mode})")

    md_keys = (
        [f"{prefix}_MD_ADDRESS_BACKUP", f"{prefix}_MD_ADDRESS", "CTP_MD_ADDRESS"]
        if backup
        else [f"{prefix}_MD_ADDRESS", "CTP_MD_ADDRESS"]
    )
    td_keys = (
        [f"{prefix}_TD_ADDRESS_BACKUP", f"{prefix}_TD_ADDRESS", "CTP_TD_ADDRESS"]
        if backup
        else [f"{prefix}_TD_ADDRESS", "CTP_TD_ADDRESS"]
    )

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


def get_pyctp_config(
    env: str | None = None,
    *,
    use_backup_front: bool | None = None,
    front_quote: str | None = None,
    front_trade: str | None = None,
) -> dict[str, str]:
    """Return connection parameters formatted for `py_ctp`."""
    info = get_ctpbee_connect_info(
        env,
        use_backup_front=use_backup_front,
        md_address=front_quote,
        td_address=front_trade,
    )
    return {
        "front_trade": info["td_address"],
        "front_quote": info["md_address"],
        "broker": info["brokerid"],
        "investor": info["userid"],
        "pwd": info["password"],
        "appid": info["appid"],
        "auth_code": info["auth_code"],
        "proc": info["product_info"],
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
