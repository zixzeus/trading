"""Unattended session launcher for Morning (08:50), Afternoon (13:20), and Night (20:50) SimNow runs."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Optional
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from options.quant_system.config import DEFAULT_STATE_DIR, SystemConfig
from options.quant_system.live_runner import run_eod_full_market_watchlist

SH_TZ = ZoneInfo("Asia/Shanghai")

SESSION_SPECS: dict[str, dict[str, object]] = {
    # 08:50 -> 11:32 CST (covers 09:00-11:30 morning session + 2m buffer)
    "morning": {"duration_sec": 9720, "refresh_watchlist": True, "label": "早盘 (09:00-11:30)"},
    # 13:20 -> 15:02 CST (covers 13:30-15:00 afternoon session + 2m buffer)
    "afternoon": {"duration_sec": 6120, "refresh_watchlist": False, "label": "午盘 (13:30-15:00)"},
    # 20:50 -> 02:32 CST (covers 21:00-02:30 night session + 2m buffer)
    "night": {"duration_sec": 20520, "refresh_watchlist": True, "label": "夜盘 (21:00-02:30)"},
}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _find_simnow_runner_pids() -> list[int]:
    """Discover any live `options.quant_system.live_runner --mode simnow` processes (including orphans)."""
    try:
        res = subprocess.run(
            ["pgrep", "-f", "options.quant_system.live_runner --mode simnow"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        return []
    pids: list[int] = []
    my_pid = os.getpid()
    for tok in (res.stdout or "").split():
        try:
            p = int(tok.strip())
            if p > 0 and p != my_pid:
                pids.append(p)
        except ValueError:
            continue
    return pids


def compute_session_duration_sec(session: str, now_dt: Optional[datetime] = None) -> int:
    """Compute exact remaining seconds until session close (+2m buffer) so daemon runs until market close."""
    spec = SESSION_SPECS[session]
    default_dur = int(spec["duration_sec"])
    now = now_dt.astimezone(SH_TZ) if now_dt is not None else datetime.now(SH_TZ)

    if session == "morning":
        target_end = now.replace(hour=11, minute=32, second=0, microsecond=0)
        if 6 <= now.hour and now < target_end:
            return max(60, int((target_end - now).total_seconds()))
        return default_dur

    if session == "afternoon":
        target_end = now.replace(hour=15, minute=2, second=0, microsecond=0)
        if 11 <= now.hour and now < target_end:
            return max(60, int((target_end - now).total_seconds()))
        return default_dur

    if session == "night":
        if now.hour >= 15:
            target_end = (now + timedelta(days=1)).replace(hour=2, minute=32, second=0, microsecond=0)
            return max(60, int((target_end - now).total_seconds()))
        if now.hour < 3:
            target_end = now.replace(hour=2, minute=32, second=0, microsecond=0)
            if now < target_end:
                return max(60, int((target_end - now).total_seconds()))
        return default_dur

    return default_dur


def stop_existing_daemon(pid_file: Path) -> dict[str, object]:
    """Gracefully stop any previous SimNow daemon recorded in `simnow_daemon.pid` as well as orphaned runners."""
    prev_pid: Optional[int] = None
    candidate_pids: list[int] = []

    if pid_file.exists():
        try:
            prev_pid = int(pid_file.read_text(encoding="utf-8").strip())
            if prev_pid > 0:
                candidate_pids.append(prev_pid)
        except ValueError:
            pass

    for extra_pid in _find_simnow_runner_pids():
        if extra_pid not in candidate_pids:
            candidate_pids.append(extra_pid)

    alive_targets = [p for p in candidate_pids if _pid_alive(p)]
    if not alive_targets:
        pid_file.unlink(missing_ok=True)
        return {"stopped_previous": False, "previous_pid": prev_pid, "stopped_pids": []}

    for p in alive_targets:
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.time() + 5.0
    while time.time() < deadline and any(_pid_alive(p) for p in alive_targets):
        time.sleep(0.3)

    for p in alive_targets:
        if _pid_alive(p):
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass

    pid_file.unlink(missing_ok=True)
    return {
        "stopped_previous": True,
        "previous_pid": prev_pid if prev_pid is not None else alive_targets[0],
        "stopped_pids": alive_targets,
    }


def launch_session(
    session: str,
    ctp_env: str = "simnow",
    wait_sec: float = 25.0,
    refresh_watchlist_override: Optional[bool] = None,
) -> dict[str, object]:
    os.chdir(REPO_ROOT)
    DEFAULT_STATE_DIR.mkdir(parents=True, exist_ok=True)
    spec = SESSION_SPECS[session]
    duration_sec = compute_session_duration_sec(session)
    should_refresh = bool(spec["refresh_watchlist"]) if refresh_watchlist_override is None else bool(refresh_watchlist_override)

    pid_file = DEFAULT_STATE_DIR / "simnow_daemon.pid"
    log_file = DEFAULT_STATE_DIR / f"simnow_{session}.log"
    watch_file = DEFAULT_STATE_DIR / "watchlist_latest.json"
    status_file = DEFAULT_STATE_DIR / "simnow_live_status.json"

    stop_info = stop_existing_daemon(pid_file)

    cfg = SystemConfig()
    if should_refresh or not watch_file.exists():
        watchlist = run_eod_full_market_watchlist(cfg, DEFAULT_STATE_DIR)
        watchlist_refreshed = True
    else:
        watchlist = json.loads(watch_file.read_text(encoding="utf-8"))
        watchlist_refreshed = False

    launch_ts = time.time()
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "options.quant_system.live_runner",
        "--mode",
        "simnow",
        "--ctp-env",
        ctp_env,
        "--duration",
        str(duration_sec),
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    with log_file.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [{datetime.now(SH_TZ).isoformat()}] Starting {session} ({spec['label']}) duration={duration_sec}s ===\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    pid_file.write_text(str(proc.pid), encoding="utf-8")

    live_status: dict[str, object] = {}
    deadline = time.time() + max(3.0, wait_sec)
    while time.time() < deadline:
        if proc.poll() is not None:
            break
        if status_file.exists() and status_file.stat().st_mtime >= launch_ts:
            try:
                live_status = json.loads(status_file.read_text(encoding="utf-8"))
                if live_status.get("inited") and live_status.get("contracts_synced", 0) > 0:
                    break
            except Exception:
                pass
        time.sleep(1.0)

    return {
        "launched_at": datetime.now(SH_TZ).isoformat(),
        "session": session,
        "session_label": spec["label"],
        "ctp_env": ctp_env,
        "duration_sec": duration_sec,
        "daemon_pid": proc.pid,
        "daemon_alive": proc.poll() is None and _pid_alive(proc.pid),
        "previous_daemon": stop_info,
        "watchlist_refreshed": watchlist_refreshed,
        "watchlist_count": len(watchlist),
        "watchlist_symbols": [w.get("ctpbee_symbol") for w in watchlist],
        "inited": bool(live_status.get("inited", False)),
        "contracts_synced": live_status.get("contracts_synced", 0),
        "subscribed_symbols": live_status.get("subscribed_symbols", []),
        "ticks_received": live_status.get("ticks_received", 0),
        "broker_positions": live_status.get("broker_positions", {}),
        "log_file": str(log_file),
        "status_file": str(status_file),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Launch SimNow ctpbee strategy daemon for a trading session")
    p.add_argument("--session", choices=["morning", "afternoon", "night"], required=True)
    p.add_argument("--ctp-env", choices=["simnow", "simnow_7x24"], default="simnow")
    p.add_argument("--wait-sec", type=float, default=25.0)
    p.add_argument(
        "--no-refresh-watchlist",
        action="store_true",
        help="Reuse existing watchlist_latest.json (useful for mid-session hot-reload)",
    )
    args = p.parse_args()

    refresh_override = False if args.no_refresh_watchlist else None
    res = launch_session(
        session=args.session,
        ctp_env=args.ctp_env,
        wait_sec=args.wait_sec,
        refresh_watchlist_override=refresh_override,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
