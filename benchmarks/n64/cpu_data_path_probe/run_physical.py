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

EXPECTED_SAMPLES = 16 * 4 * 7  # rows x conditions x reps (cart under PI runs last)


def capture(live, port: str, rom: Path, out: Path, repeat: int, deadline_s: float) -> Path:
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
                    if "T64CPU,DONE," in line:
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
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=300.0, help="seconds per repeat")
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
    with sc64_session("cpu data path probe (b-5fbif.9)", wait_timeout=3600, hold_timeout=1200,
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
            log_path = capture(live, port, rom, out, repeat, a.deadline)
            res = analyze(log_path, "PHYS", rom)
            (out / f"analysis-{repeat}.json").write_text(json.dumps(res, indent=2) + "\n")
            (out / f"analysis-{repeat}.md").write_text(markdown(res, "PHYS"))
            receipt["repeats"].append({"log": log_path.name, "samples": res["sample_count"], "done": res["done"]})
            if res["sample_count"] != EXPECTED_SAMPLES or not res["done"] or not res["done"]["ok"]:
                (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
                raise RuntimeError(f"repeat {repeat}: {res['sample_count']} samples, done={res['done']}")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"PHYS_DONE {out}")


if __name__ == "__main__":
    main()
