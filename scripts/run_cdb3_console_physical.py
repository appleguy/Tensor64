#!/usr/bin/env python3
"""One guarded CDB3 console run: upload, capture USB debug until the telemetry
save completes, download SRAM, extract telemetry. No strict verifier here."""
import datetime as dt, hashlib, json, os, queue, subprocess, sys, threading, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live
from sc64_lock import sc64_session

rom = Path(sys.argv[1]).resolve(); out = Path(sys.argv[2]).resolve()
restore = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=False)
sha = hashlib.sha256(rom.read_bytes()).hexdigest()
receipt = {"schema": "t64-cdb3-console-run-v1", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "rom": rom.name, "rom_sha256": sha, "status": "starting",
           "physical_upload_performed": False, "save_dma_complete": False,
           "status_passed": False, "status_failed": False}
def save():
    receipt["updated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
save()

with sc64_session("CDB3 console 4-prompt run; <=35min", wait_timeout=120.0, hold_timeout=2400.0,
                  preflight_ping=True, teardown_reboot=False) as session:
    port = live.choose_port(); receipt["port"] = port; save()
    cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                         "--no-shadow", str(rom)], stdin=subprocess.PIPE, text=True,
                        capture_output=True, timeout=240)
    (out / "upload.log").write_text(cp.stdout + cp.stderr)
    if cp.returncode:
        receipt["status"] = "upload_failed"; receipt["upload_rc"] = cp.returncode; save()
        raise SystemExit("upload failed")
    session.record_rom(rom)
    receipt["physical_upload_performed"] = True; receipt["status"] = "uploaded"; save()
    proc = live.debug_process(port, cwd=out)
    q: queue.Queue[str | None] = queue.Queue()
    def reader():
        try:
            for line in proc.stdout:
                q.put(line)
        finally:
            q.put(None)
    threading.Thread(target=reader, daemon=True).start()
    deadline = time.monotonic() + 1900.0
    lines = 0
    with (out / "guest_usb.log").open("w") as log:
        while time.monotonic() < deadline:
            try:
                line = q.get(timeout=1.0)
            except queue.Empty:
                if proc.poll() is not None: break
                continue
            if line is None: break
            log.write(line); log.flush(); lines += 1
            print(line, end="", flush=True)
            if "STATUS,heldout_x5_v6,passed" in line: receipt["status_passed"] = True
            if "STATUS,heldout_x5_v6,failed" in line: receipt["status_failed"] = True
            if "SAVE_DMA_COMPLETE,DONE" in line: receipt["save_dma_complete"] = True
            if receipt["status_passed"] or receipt["status_failed"]:
                if receipt["save_dma_complete"]: break
                deadline = min(deadline, time.monotonic() + 45.0)
    live.terminate_child(proc)
    receipt["usb_lines"] = lines
    dl = subprocess.run([str(live.DEPLOYER), "-p", port, "download", "save", str(out / "telemetry.sav")],
                        capture_output=True, text=True, timeout=120)
    (out / "download.log").write_text(dl.stdout + dl.stderr)
    if dl.returncode == 0:
        ex = subprocess.run([sys.executable, str(ROOT / "benchmarks/n64/extract_hardware_telemetry.py"),
                             str(out / "telemetry.sav"), "--allow-partial", "-o", str(out / "telemetry.txt")],
                            cwd=ROOT, capture_output=True, text=True)
        (out / "extractor.log").write_text(ex.stdout + ex.stderr)
        receipt["telemetry_extracted"] = ex.returncode == 0
    if restore is not None:
        rp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                             "--no-shadow", str(restore)], stdin=subprocess.PIPE, text=True,
                            capture_output=True, timeout=240)
        (out / "restore.log").write_text(rp.stdout + rp.stderr)
        receipt["restore_rom_sha256"] = hashlib.sha256(restore.read_bytes()).hexdigest()
        receipt["restore_upload_rc"] = rp.returncode
    receipt["status"] = "complete" if (receipt["status_passed"] or receipt["status_failed"]) else "no_status"
    save()
print(json.dumps({k: receipt.get(k) for k in ("status", "status_passed", "status_failed",
      "save_dma_complete", "usb_lines", "rom_sha256", "restore_rom_sha256")}, indent=1))
