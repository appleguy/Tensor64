#!/usr/bin/env python3
"""Console run of a Q6 rsp_multipos ROM (run-sheet step 6: P1 candidate, P3 probe).

Takes the SC64 lock through sc64_session, uploads the ROM with
`upload --reboot --save-type sram --no-shadow` per boot (the October
lead-runner recipe), captures the USB log until T64MPQ,DONE, then does a
full ROM readback via `download save` and binds both digests in a receipt.
Offline oracle-hash validation is a separate step (q6_expected_output_hashes.json).

    python3 run_q6_phys.py --rom <rom> --output <dir> [--boots 2] [--deadline 300]
"""
import argparse
import hashlib
import json
import os
import select
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import sc64_live as live  # noqa: E402
from sc64_lock import sc64_session  # noqa: E402


def boot(live, port: str, rom: Path, out: Path, n: int, deadline_s: float) -> dict:
    cp = live.deployer_cmd(
        port, ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)],
        timeout=240)
    (out / f"upload-{n}.log").write_text(cp.stdout + cp.stderr)
    if cp.returncode:
        raise RuntimeError(f"upload failed (boot {n})")
    log_path = out / f"guest-{n}.log"
    proc = live.debug_process(port)
    done = ""
    pending = ""
    try:
        with log_path.open("w") as log:
            end = time.monotonic() + deadline_s
            while time.monotonic() < end:
                if done:
                    break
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
                    if "T64MPQ,DONE" in line:
                        done = line.strip()
    finally:
        live.terminate_child(proc)
    # Full ROM readback from cart space (deferred until after the bounded
    # capture, per the October recipe). The ROM is at SC64 space 0x0 (the
    # N64's 0x10000000 cart window); verified by dump of the parked ROM.
    rb = out / f"readback-{n}.bin"
    dl = live.deployer_cmd(
        port, ["dump", "0x0", str(rom.stat().st_size), str(rb)], timeout=300)
    (out / f"readback-{n}.log").write_text(dl.stdout + dl.stderr)
    if dl.returncode or not rb.is_file():
        raise RuntimeError(f"readback failed (boot {n})")
    rb_sha = hashlib.sha256(rb.read_bytes()).hexdigest()
    # The guest updates a runtime status record inside its own ROM image
    # (date/time, ROM name, build sha, PENDING->RUN) at build-dependent
    # offsets, so a post-run readback differs from the file exactly there.
    # Integrity check: the differences must form one small window (<= 64 B),
    # and the readback must embed this ROM's sha-8 prefix immediately
    # followed by "RUN" (the record reports the ROM that actually ran).
    rom_b, rb_b = rom.read_bytes(), rb.read_bytes()
    if len(rom_b) != len(rb_b):
        raise RuntimeError(f"readback size mismatch (boot {n})")
    diff = [i for i in range(len(rom_b)) if rom_b[i] != rb_b[i]]
    if diff and (max(diff) - min(diff) + 1) > 64:
        raise RuntimeError(f"readback differs over more than one small window "
                           f"(boot {n}): {hex(min(diff))}-..-{hex(max(diff))}")
    pos = rb_b.find(rom_sha[:8].encode())
    if pos < 0 or rb_b[pos + 8:pos + 11] != b"RUN":
        raise RuntimeError(f"status record does not report this ROM running "
                           f"(boot {n}): sha_pos={pos}")
    if diff and not (min(diff) >= pos - 40 and max(diff) <= pos + 20):
        raise RuntimeError(f"readback differs away from the status record "
                           f"(boot {n}): {hex(min(diff))}-..-{hex(max(diff))} vs {hex(pos)}")
    samples = sum(1 for ln in log_path.read_text(errors="replace").splitlines()
                  if ln.startswith("T64MPQ,SAMPLE,"))
    if not done:
        raise RuntimeError(f"missing T64MPQ,DONE (boot {n}); raw log kept at {log_path}")
    return {"boot": n, "log": log_path.name, "samples": samples,
            "done": done, "readback_sha256": rb_sha,
            "status_diff_bytes": len(diff)}


rom_sha = None


def main() -> None:
    global rom_sha
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--boots", type=int, default=2)
    ap.add_argument("--deadline", type=float, default=300.0)
    a = ap.parse_args()
    live.guard()
    rom, out = a.rom.resolve(), a.output.resolve()
    if out.exists():
        raise SystemExit("output already exists")
    out.mkdir(parents=True)
    rom_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    (out / "rom_sha256.txt").write_text(rom_sha + "\n")
    receipt = {"rom_sha256": rom_sha, "boots": [], "evidence": "PHYS"}
    with sc64_session("q6 physical run"):
        port = live.choose_port(None)
        receipt["port"] = port
        for n in range(1, a.boots + 1):
            receipt["boots"].append(boot(live, port, rom, out, n, a.deadline))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
