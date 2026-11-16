#!/usr/bin/env python3
"""b-2lec console ABBA: one sc64_session per ROM, capture USB debug log until T64IRQ,DONE.

usage: run_b2lec_codec_probe_physical.py OUTDIR FMT[,FMT...]   (e.g. 0,1,2,2,1,0)
"""
import select, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sc64_live as live
from sc64_lock import sc64_session

ROMS = Path("/Volumes/NVM/Tensor64-Private/working/b2lec-prod-route")

def run(fmt: int, out: Path, budget: float = 900.0) -> bool:
    rom = ROMS / f"format{fmt}" / f"probe{fmt}.z64"
    log = out / f"console_f{fmt}.log"
    with sc64_session(f"b-2lec codec probe fmt{fmt}", wait_timeout=3600, hold_timeout=1500,
                      preflight_ping=True, teardown_reboot=True) as session:
        port = live.choose_port()
        cp = subprocess.run([str(live.DEPLOYER), "-p", port, "upload", "--reboot", "--save-type", "sram",
                             "--no-shadow", str(rom)], stdin=subprocess.PIPE, text=True,
                            capture_output=True, timeout=180)
        live.print_cp(cp)
        if cp.returncode:
            raise RuntimeError(f"upload failed {cp.returncode}")
        session.record_rom(rom)
        proc = live.debug_process(port, cwd=out)
        t0 = time.monotonic(); ok = False
        with log.open("w") as f:
            while time.monotonic() - t0 < budget:
                r, _, _ = select.select([proc.stdout], [], [], 5)
                if not r:
                    continue
                line = proc.stdout.readline()
                if not line:
                    break
                f.write(line); f.flush()
                if "T64IRQ,DONE" in line:
                    ok = "ok=1" in line; break
        live.terminate_child(proc)
        session.record_result("OK" if ok else "FAIL")
    print(f"fmt{fmt} ok={ok} -> {log}", flush=True)
    return ok

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    seq = [int(x) for x in sys.argv[2].split(",")]
    for i, fmt in enumerate(seq):
        sub = out / f"run{i}"; sub.mkdir(exist_ok=True)
        if not run(fmt, sub):
            sys.exit(f"run{i} fmt{fmt} failed")
