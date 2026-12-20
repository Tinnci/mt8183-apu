#!/usr/bin/env python3
"""Unified Home Assistant + MT8183 VP6 appliance health checker."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.error
import urllib.request

EXPECTED_CONTAINERS = (
    "homeassistant",
    "matter-server",
    "doubao-asr",
    "wakeword",
    "mosquitto",
)
EXPECTED_PORTS = (8123, 1883, 10400, 10401)


def _is_native_mww_active() -> bool:
    """Return True when vp6-vad-proxy runs local native_mww and :10400 is retired."""
    override = os.environ.get("KUKUI_EXPECT_WAKEWORD", "").strip().lower()
    if override in ("1", "true", "yes"):
        return False
    if override in ("0", "false", "no"):
        return True
    state_path = Path(os.environ.get("VP6_VAD_STATE", "/run/user/10000/vp6-vad.json"))
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return str(data.get("mode") or "").strip().lower() == "native_mww"
    except Exception:
        return False


def _expected_containers() -> tuple[str, ...]:
    if _is_native_mww_active():
        return tuple(c for c in EXPECTED_CONTAINERS if c != "wakeword")
    return EXPECTED_CONTAINERS


def _expected_ports() -> tuple[int, ...]:
    if _is_native_mww_active():
        return tuple(p for p in EXPECTED_PORTS if p != 10400)
    return EXPECTED_PORTS
EXPECTED_USER_UNITS = (
    "vp6-proximity.service",
    "vp6-vad-proxy.service",
    "kukui-display-agent.service",
    "wyoming-satellite.service",
)


def _run(cmd: list[str], env: dict[str, str] | None = None, timeout: int = 8) -> tuple[int, str, str]:
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def _user_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/10000")
    env.setdefault("DBUS_SESSION_BUS_ADDRESS", "unix:path=/run/user/10000/bus")
    return env


def _user_ctl(*args: str) -> tuple[int, str, str]:
    if os.geteuid() == 0:
        cmd_str = "export XDG_RUNTIME_DIR=/run/user/10000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/10000/bus; systemctl --user " + " ".join(args)
        return _run(["su", "-", "user", "-c", cmd_str])
    return _run(["systemctl", "--user", *args], env=_user_env())


def _listening_tcp_ports() -> set[int]:
    ports: set[int] = set()
    for p_str in ("/proc/net/tcp", "/proc/net/tcp6"):
        p = Path(p_str)
        if not p.exists():
            continue
        for line in p.read_text().splitlines()[1:]:
            parts = line.split()
            if len(parts) < 4 or parts[3] != "0A":
                continue
            _, hex_port = parts[1].rsplit(":", 1)
            ports.add(int(hex_port, 16))
    return ports


def collect_health() -> tuple[bool, list[dict[str, object]]]:
    checks: list[dict[str, object]] = []

    def add(name: str, ok: bool, detail: object) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. System failed units
    rc, out, err = _run(["systemctl", "--failed", "--no-legend", "--plain"])
    failed_sys = [ln for ln in out.splitlines() if ln.strip()] if rc == 0 else [err or "systemctl failed"]
    add("systemd_system_failed", rc == 0 and len(failed_sys) == 0, failed_sys)

    # 2. User failed units
    rc, out, err = _user_ctl("--failed", "--no-legend", "--plain")
    failed_usr = [ln for ln in out.splitlines() if ln.strip()] if rc == 0 else [err or "systemctl --user failed"]
    add("systemd_user_failed", rc == 0 and len(failed_usr) == 0, failed_usr)

    # 3. User daemon units active
    unit_states: dict[str, str] = {}
    units_ok = True
    for u in EXPECTED_USER_UNITS:
        rc_u, out_u, err_u = _user_ctl("is-active", u)
        st = out_u or err_u or f"rc={rc_u}"
        unit_states[u] = st
        if st != "active":
            units_ok = False
    add("user_services_active", units_ok, unit_states)

    # 4. Docker containers running + RestartPolicy == always
    expected_containers = _expected_containers()
    rc, out, err = _run([
        "docker", "inspect",
        "--format", "{{.Name}}={{.State.Running}}:{{.HostConfig.RestartPolicy.Name}}",
        *expected_containers,
    ])
    docker_info: dict[str, str] = {}
    docker_ok = rc == 0
    for ln in out.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            docker_info[k.lstrip("/")] = v
            if v != "true:always":
                docker_ok = False
    for c in expected_containers:
        if c not in docker_info:
            docker_ok = False
            docker_info[c] = "missing"
    add("docker_containers", docker_ok, docker_info if docker_ok else {"states": docker_info, "err": err})

    # 5. VP6 remoteproc states & recent mtk-iommu faults
    rp_states: dict[str, str] = {}
    rp_ok = True
    for rp in ("remoteproc1", "remoteproc2"):
        p = Path(f"/sys/class/remoteproc/{rp}/state")
        st = p.read_text().strip() if p.exists() else "missing"
        rp_states[rp] = st
        if st != "running":
            rp_ok = False
    add("vp6_remoteproc", rp_ok, rp_states)

    rc_dm, out_dm, err_dm = _run(["dmesg"])
    if rc_dm == 0:
        lines = out_dm.splitlines()
        last_up = -1
        for idx, ln in enumerate(lines):
            if "remote processor" in ln and "is now up" in ln:
                last_up = idx
        recent_faults = [ln for ln in lines[max(0, last_up):] if "mtk-iommu" in ln and "fault" in ln]
        add("iommu_faults_since_boot", len(recent_faults) == 0, len(recent_faults))
    else:
        add("iommu_faults_since_boot", False, err_dm or "dmesg unreadable")

    # 6. Listening TCP ports
    listening = _listening_tcp_ports()
    port_map = {p: (p in listening) for p in _expected_ports()}
    add("tcp_ports_listening", all(port_map.values()), port_map)

    # 7. Charge limit & /boot read-only mount
    rc_cl, out_cl, _ = _run(["systemctl", "is-active", "kukui-charge-limit.service"])
    cl_detail: dict[str, object] = {"service": out_cl}
    cl_ok = out_cl == "active"
    cl_bin = Path("/usr/local/sbin/kukui-charge-limit")
    if cl_bin.exists():
        rc_s, out_s, err_s = _run([str(cl_bin), "status"])
        if rc_s == 0 and out_s:
            cl_detail["status"] = out_s
            m_cv = re.search(r"chg_v=(\d+)mV", out_s)
            m_rng = re.search(r"lower=(-?\d+)%\s+upper=(-?\d+)%", out_s)
            cv_ok = m_cv is not None and 3800 <= int(m_cv.group(1)) <= 4200
            rng_ok = m_rng is not None and 20 <= int(m_rng.group(1)) <= int(m_rng.group(2)) <= 80
            if not (cv_ok or rng_ok):
                cl_ok = False
        elif err_s:
            cl_detail["status_note"] = err_s
    vbus_path = Path("/sys/class/power_supply/CROS_USBPD_CHARGER0/voltage_now")
    online_path = Path("/sys/class/power_supply/CROS_USBPD_CHARGER0/online")
    if vbus_path.is_file() and online_path.is_file():
        try:
            usb_online = online_path.read_text().strip() == "1"
            vbus_mv = int(vbus_path.read_text().strip()) // 1000
            cl_detail["usb_online"] = usb_online
            cl_detail["vbus_mv"] = vbus_mv
            if usb_online and vbus_mv < 4550:
                cl_detail["vbus_warning"] = f"low Vbus ({vbus_mv}mV < 4550mV); check USB cable/adapter"
        except (OSError, ValueError):
            pass
    add("charge_limit", cl_ok, cl_detail)

    boot_opts = ""
    boot_ro = False
    for ln in Path("/proc/mounts").read_text().splitlines():
        cols = ln.split()
        if len(cols) >= 4 and cols[1] == "/boot":
            boot_opts = cols[3]
            boot_ro = "ro" in boot_opts.split(",")
            break
    add("boot_mounted_ro", boot_ro, boot_opts or "not mounted")

    # 8. Home Assistant HTTP check
    ha_code = 0
    ha_ok = False
    try:
        req = urllib.request.Request("http://127.0.0.1:8123/", method="GET")
        with urllib.request.urlopen(req, timeout=4) as resp:
            ha_code = resp.status
            ha_ok = 200 <= ha_code < 400
    except urllib.error.HTTPError as e:
        ha_code = e.code
        ha_ok = e.code in (401, 403)
    except Exception as exc:
        ha_code = -1
        ha_ok = False
        add("home_assistant_http", ha_ok, str(exc))
    else:
        add("home_assistant_http", ha_ok, f"HTTP {ha_code}")

    overall = all(bool(c["ok"]) for c in checks)
    return overall, checks


def main() -> int:
    ap = argparse.ArgumentParser(description="MT8183 Home Assistant appliance unified health check")
    ap.add_argument("--json", action="store_true", help="Print JSON report")
    args = ap.parse_args()

    overall, checks = collect_health()
    if args.json:
        print(json.dumps({"healthy": overall, "checks": checks}, indent=2))
    else:
        for c in checks:
            tag = "PASS" if c["ok"] else "FAIL"
            print(f"[{tag}] {c['name']}: {c['detail']}")
        print(f"OVERALL: {'HEALTHY' if overall else 'UNHEALTHY'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
