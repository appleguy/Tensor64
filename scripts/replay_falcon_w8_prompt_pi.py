"""Host replay of the production PI adapter on either pinned offline raw ROM."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from .audit_falcon_w8_raw_tapes import CADENCE_ROM, RUNTIME_ROM
from .verify_falcon_w8_raw_prompt_rom import verify

ROOT = Path(__file__).resolve().parents[1]
N64 = ROOT / "benchmarks/n64"
PLACE = ROOT / "codesign/rdram_placer"
SHIM = """#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
uint32_t dfs_rom_addr(const char *);
size_t dfs_rom_size(const char *);
void data_cache_hit_invalidate(void *, size_t);
void dma_read(void *, uint32_t, size_t);
"""
PINS = {RUNTIME_ROM: (0x1006a3b0, 116), CADENCE_ROM: (0x1006a5b0, 118)}


def replay(rom):
    bound = verify(rom)
    digest = bound["rom_sha256"]
    if digest not in PINS:
        raise ValueError("ROM is not either pinned offline raw candidate")
    base, calls = PINS[digest]
    start = bound["encoder_rom_offset"]
    if int(bound["encoder_pi_start"], 16) != base:
        raise ValueError("independent PI base disagrees with linked base")
    with TemporaryDirectory(prefix="fw8-pi-host-") as scratch:
        w = Path(scratch)
        (w / "libdragon.h").write_text(SHIM)
        asset = w / "asset.bin"
        asset.write_bytes(rom[start:start + bound["encoder_bytes"]])
        exe = w / "replay"
        g3 = N64 / "g3_champ16k_runtime_v1"
        d = N64 / "falcon_w8"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-I", str(w), "-I", str(d), "-I", str(g3), "-I", str(PLACE),
                        str(d / "runtime_prompt_pi.c"), str(d / "host_prompt_pi_replay.c"),
                        str(g3 / "visitor_cart_reader.c"),
                        *(str(PLACE / name) for name in ("falcon_w8_text.c", "falcon_w8_text_encode.c",
                                                         "falcon_w8_cart_bpe.c")), "-o", str(exe)], check=True)
        report = subprocess.check_output([str(exe), str(asset), f"{base:x}"], text=True).splitlines()
    expected = (2, 40, calls, 42116)
    counts = tuple(map(int, report[0].split()))
    packets = [tuple(map(int, line.split())) for line in report[1:-1]]
    if (counts != expected or len(packets) != 2 + calls or
            sum(n for _, n in packets[:2]) != 40 or sum(n for _, n in packets[2:]) != 42116):
        raise ValueError("replayed traffic disagrees with the independent candidate counts")
    return dict(rom_sha256=digest, encoder_sha256=bound["encoder_sha256"], base=f"0x{base:08x}",
                init_reads=2, init_bytes=40, encode_reads=calls, encode_bytes=42116,
                ids=list(map(int, report[-1].split())),
                dma_trace_sha256=hashlib.sha256(b"".join(struct.pack(">II", *r) for r in packets)).hexdigest(),
                rejection_checks=["wrong count", "absent DFS member", "odd address", "USB aperture overlap",
                                  "wrong extent", "invalid encoder magic", "bank control ID mismatch"],
                scope="actual C adapter with host copy/cache-order shim; no device, timing, or run admission")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom", type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.rom.read_bytes()), indent=2, sort_keys=True))
