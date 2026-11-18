#!/usr/bin/env python3
"""Physical acceptance: which silent hangs does a host AUX REBOOT recover?

Per kind (see benchmarks/n64/hang_recovery_probe): upload --reboot the kind's
ROM, read the USB log until T64HANG,ENTER, wait 2.0 s, send AUX REBOOT with the
same code the session teardown uses (SC64Session.reboot ->
scripts/sc64_aux_control.py reboot), then record host monotonic times and the
guest's next lines. Run only by the console owner; holds the SC64 lock.

The deployer debug reader and sc64_aux_control cannot share the serial port
safely, so the reader is stopped before REBOOT is sent and restarted after the
send returns (the guest waits 3 s before its first post-boot line; any lines
printed in the gap are drained from the cart's USB buffer by the new reader,
so their host timestamps are upper bounds). The "echo" time is the return of
sc64_aux_control.py reboot (what SC64Session.reboot runs), which succeeds only
when the matching AUX echo packet was received (echo_source=reboot_ack_return);
its --trace stderr (every SC64 packet after the send) is kept as send_trace.

v2 (2026-10-20): builds and captures under hang_recovery_v2; v1 artifacts stay
in hang_recovery_v1 (capture 20261020-070318).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
PROBE_DIR = ROOT / "benchmarks/n64/hang_recovery_probe"
sys.path.insert(0, str(PROBE_DIR))

import verify_capture as vc  # noqa: E402

BUILD_DIR = Path("/Volumes/NVM/Tensor64-Private/working/hang_recovery_v2/build")
CAPTURE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/hang_recovery_v2/captures")
WAIT_AFTER_ENTER_S = 2.0
REBOOT_SEND_TIMEOUT_S = 16.0  # spin_irq_off echoes only after ~8 s
ENTER_TIMEOUT_S = 25.0
POST_TIMEOUT_S = 30.0


class Reader:
    """Collects deployer debug output lines with host monotonic timestamps."""

    def __init__(self, live, port: str, segment: int, logf):
        self.proc = live.debug_process(port)
        self.live = live
        self.lines: list[dict] = []
        self.segment = segment
        self.logf = logf
        self._lock = threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        for text in self.proc.stdout:
            now = time.monotonic()
            with self._lock:
                self.lines.append({"t": now, "segment": self.segment, "text": text.rstrip("\n")})
                self.logf.write(text if text.endswith("\n") else text + "\n")
                self.logf.flush()

    def snapshot(self):
        with self._lock:
            return list(self.lines)

    def wait_for(self, event: str, timeout: float):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for l in self.snapshot():
                if f"T64HANG,{event}," in l["text"]:
                    return l
            time.sleep(0.05)
        return None

    def stop(self):
        self.live.terminate_child(self.proc)
        self._t.join(timeout=2)


def run_kind(session, live, port: str, kind: str, logf) -> dict:
    from sc64_lock import delegated_lock_options
    rom = BUILD_DIR / f"hang_probe_{kind}.z64"
    rec: dict = {"kind": kind, "rom": str(rom), "times": {}, "lines": [],
                 "echo_ok": False, "echo_source": "reboot_ack_return",
                 "identify_ok": False, "next_line": None, "outcome": None}
    t = rec["times"]
    logf.write(f"# kind {kind}\n")
    cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "none", "--no-shadow", str(rom)], timeout=30)
    t["t_upload_done"] = time.monotonic()
    if cp.returncode != 0:
        rec["outcome"] = "missing_enter"
        rec["error"] = f"upload failed rc={cp.returncode}: {cp.stderr.strip()[:300]}"
        return rec
    logf.write("# segment 1 (pre-send)\n")
    rd = Reader(live, port, 1, logf)
    enter = rd.wait_for("ENTER", ENTER_TIMEOUT_S)
    if enter is None:
        rd.stop()
        rec["lines"] = rd.snapshot()
        rec["outcome"] = "missing_enter"
        return rec
    t["t_enter"] = enter["t"]
    time.sleep(WAIT_AFTER_ENTER_S)
    rd.stop()
    pre = rd.snapshot()

    t["t_send"] = time.monotonic()
    # Same script and command as SC64Session.reboot (teardown), plus --trace so the capture keeps
    # every SC64 packet (CMP X = MCU took the AUX write; PKT X = guest echo, matching or not).
    try:
        res = subprocess.run(
            [sys.executable, str(ROOT / "scripts/sc64_aux_control.py"), "reboot", "--no-lock",
             "--trace", "--timeout", str(REBOOT_SEND_TIMEOUT_S)],
            capture_output=True, text=True, **delegated_lock_options(session.lock_fp))
        ok = res.returncode == 0
        rec["send_rc"] = res.returncode
        rec["send_stdout"] = res.stdout
        rec["send_trace"] = res.stderr
    except Exception as exc:  # noqa: BLE001
        ok = False
        rec["send_error"] = repr(exc)
    t["t_echo"] = time.monotonic() if ok else None
    rec["echo_ok"] = bool(ok)

    logf.write("# segment 2 (post-send)\n")
    rd2 = Reader(live, port, 2, logf)
    nxt = None
    end = time.monotonic() + POST_TIMEOUT_S
    while time.monotonic() < end:
        post = [l for l in rd2.snapshot() if "T64HANG," in l["text"]]
        if any("T64HANG,REBOOTED," in l["text"] or "T64HANG,IDLE," in l["text"] for l in post):
            break
        time.sleep(0.1)
    post_all = rd2.snapshot()
    rd2.stop()
    for l in post_all:
        if any(f"T64HANG,{e}," in l["text"] for e in ("REBOOTED", "IDLE", "ARMED", "EXPIRED")):
            nxt = l
            break
    t["t_next_line"] = nxt["t"] if nxt else None
    rec["next_line"] = nxt["text"] if nxt else None
    rec["lines"] = pre + post_all

    t0 = time.monotonic()
    try:
        session.identify(timeout=5.0)
        rec["identify_ok"] = True
        t["t_identify"] = time.monotonic()
    except Exception as exc:  # noqa: BLE001
        rec["identify_error"] = repr(exc)
        t["t_identify"] = None
    rec["identify_wait_s"] = time.monotonic() - t0

    events = vc.parse_events(l["text"] for l in post_all)
    echo_latency = (t["t_echo"] - t["t_send"]) if t.get("t_echo") else None
    rec["echo_latency_s"] = echo_latency
    rec["outcome"] = vc.classify(events, ok, echo_latency)
    if not ok and rec["outcome"] == "recovered":
        rec["note"] = "REBOOTED observed but no AUX ack returned"
    if not ok and any(e[0] == "REBOOTED" for e in events):
        rec["guest_self_rebooted"] = True
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", action="append", choices=vc.KINDS,
                    help="repeatable (default: all)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check ROMs and print the plan; touch no hardware")
    args = ap.parse_args()
    kinds = args.kind or list(vc.KINDS)

    missing = [k for k in kinds if not (BUILD_DIR / f"hang_probe_{k}.z64").is_file()]
    if args.dry_run:
        print("[hang_recovery] DRY RUN: no console, lock or USB access")
        for k in kinds:
            p = BUILD_DIR / f"hang_probe_{k}.z64"
            print(f"  {k}: {p} {'OK' if p.is_file() else 'MISSING'}")
        print(f"  per kind: upload --reboot; read until ENTER; wait {WAIT_AFTER_ENTER_S}s; "
              f"SC64Session.reboot(timeout={REBOOT_SEND_TIMEOUT_S}); restart reader; identify")
        print(f"  captures -> {CAPTURE_ROOT}/<stamp>/")
        return 1 if missing else 0
    if missing:
        print(f"Error: missing ROMs: {missing}", file=sys.stderr)
        return 1

    import sc64_live as live
    from sc64_lock import sc64_session

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    outdir = CAPTURE_ROOT / stamp
    outdir.mkdir(parents=True)
    summary = {"schema": "t64_hang_recovery_v1", "stamp": stamp, "kinds": [],
               "stopped_early": None,
               "send_timeout_s": REBOOT_SEND_TIMEOUT_S,
               "wait_after_enter_s": WAIT_AFTER_ENTER_S}
    rc = 0
    with open(outdir / "usb.log", "w") as logf, \
            sc64_session("hang-recovery-test", wait_timeout=30.0, teardown_reboot=False) as session:
        port = live.choose_port()
        print(f"[hang_recovery] session active on {port}; capture -> {outdir}")
        for kind in kinds:
            print(f"[hang_recovery] === {kind} ===")
            rec = run_kind(session, live, port, kind, logf)
            summary["kinds"].append(rec)
            print(f"[hang_recovery] {kind}: outcome={rec['outcome']} echo_ok={rec['echo_ok']} "
                  f"identify_ok={rec['identify_ok']} next={rec['next_line']}")
            if rec["outcome"] == "not_recovered" and not rec["identify_ok"]:
                summary["stopped_early"] = {"kind": kind, "state": "not_recovered and identify() failed"}
                print(f"[hang_recovery] STOP: {kind} not_recovered and identify failed; "
                      f"console state unknown (cart did not answer). No further kinds.", file=sys.stderr)
                rc = 3
                break
            if rec["outcome"] == "missing_enter":
                rc = rc or 2
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    errs = vc.verify_summary(summary, (outdir / "usb.log").read_text(errors="replace"))
    for e in errs:
        print(f"[hang_recovery] verify: {e}", file=sys.stderr)
    print(f"[hang_recovery] summary: {outdir / 'summary.json'}")
    return rc or (4 if errs else 0)


if __name__ == "__main__":
    sys.exit(main())
