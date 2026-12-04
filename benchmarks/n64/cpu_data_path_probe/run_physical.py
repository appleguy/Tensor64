#!/usr/bin/env python3
"""Console run of cpu_data_path_probe.z64 for the T64 Console lane (b-5fbif.9).

Takes the SC64 lock through sc64_session, uploads the ROM twice, keeps raw
guest logs, checks the sample set and writes PHYS tables with analyze_log.py.
Build lanes never run this; only the console lane holding the SC64 lock does.

    cd benchmarks/n64/cpu_data_path_probe && make
    python3 run_physical.py --rom cpu_data_path_probe.z64 \
        --output /Volumes/NVM/Tensor64-Private/results/<UTC>-cpu-data-path-probe-phys
"""
import argparse
import hashlib
import json
import os
import select
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(HERE))

from analyze_log import analyze, markdown  # noqa: E402

EXPECTED_SAMPLES = 16 * 5 * 7  # rows x conditions x reps (cart under PI runs last)
EXPECTED_INVALID_SAMPLES = 42  # DMEM rows under SP DMA and cart reads under PI


def capture(live, port: str, rom: Path, out: Path, repeat: int, deadline_s: float,
            step9: bool = False) -> Path:
    cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)], timeout=240)
    (out / f"upload-{repeat}.log").write_text(cp.stdout + cp.stderr)
    if cp.returncode:
        raise RuntimeError(f"upload failed (repeat {repeat})")
    log_path = out / f"guest-{repeat}.log"
    proc = live.debug_process(port)
    done = False
    pending = ""
    try:
        with log_path.open("w") as log:
            deadline = time.monotonic() + deadline_s
            while time.monotonic() < deadline and not done:
                ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
                if not ready:
                    if proc.poll() is not None:
                        break
                    continue
                chunk = os.read(proc.stdout.fileno(), 65536)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                log.write(text)
                log.flush()
                pending += text
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if "T64BENCH,CRASH," in line or "RSP CRASH" in line:
                        raise RuntimeError(line)
                    if "T64CPU,DONE," in line and not step9:
                        done = True
                    if step9 and "T64CPU,STEP9_DONE" in line:
                        done = True
    finally:
        live.terminate_child(proc)
    if not done:
        raise RuntimeError(f"missing T64CPU,DONE line (repeat {repeat}); raw log kept at {log_path}")
    return log_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--port")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--deadline", type=float, default=300.0, help="seconds per repeat")
    ap.add_argument("--step9", action="store_true",
                    help="wait for T64CPU,STEP9_DONE (STEP9=1 build) instead of stopping at T64CPU,DONE")
    a = ap.parse_args()
    import sc64_live as live
    from sc64_lock import sc64_session

    rom, out = a.rom.resolve(), a.output.resolve()
    if out.exists():
        raise SystemExit("output already exists")
    if rom.stat().st_size < 0x400000:
        raise SystemExit("ROM lacks the 2 MiB cart payload; build with make")
    live.guard()
    digest = hashlib.sha256(rom.read_bytes()).hexdigest()
    receipt = {"rom_sha256": digest, "repeats": [], "evidence": "PHYS"}
    with sc64_session("cpu data path probe (b-5fbif.5)", wait_timeout=3600, hold_timeout=1200,
                      preflight_ping=True, teardown_reboot=True):
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(rom, out / rom.name)
        elf = HERE / "obj" / "cpu_data_path_probe.elf"
        if elf.is_file():
            shutil.copyfile(elf, out / elf.name)
        (out / "rom_sha256.txt").write_text(digest + "\n")
        port = live.choose_port(a.port)
        receipt["port"] = port
        for repeat in range(a.repeats):
            log_path = capture(live, port, rom, out, repeat, a.deadline, a.step9)
            res = analyze(log_path, "PHYS", rom)
            (out / f"analysis-{repeat}.json").write_text(json.dumps(res, indent=2) + "\n")
            (out / f"analysis-{repeat}.md").write_text(markdown(res, "PHYS"))
            compute = [e for e in res["table"] if e["cond"] == "sp_compute"]
            compute_ok = len(compute) == 16 and all(
                e["sp_active_whole_window"] is True and e["sp_dma_zero"] is True
                and e["sp_compute_iters_median"] > 0 for e in compute
            )
            receipt["repeats"].append({"log": log_path.name, "samples": res["sample_count"],
                                       "expected_invalid": res["expected_invalid_count"], "done": res["done"]})
            if (res["sample_count"] != EXPECTED_SAMPLES or
                    res["expected_invalid_count"] != EXPECTED_INVALID_SAMPLES or
                    not res["done"] or res["done"]["expected_invalid"] != EXPECTED_INVALID_SAMPLES or
                    not res["done"]["ok"] or not compute_ok):
                (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
                raise RuntimeError(f"repeat {repeat}: samples={res['sample_count']} expected_invalid="
                                   f"{res['expected_invalid_count']} compute_ok={compute_ok} done={res['done']}")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PHYS_DONE {out}")


if __name__ == "__main__":
    main()
