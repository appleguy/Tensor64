"""Audit the carrier placement and hardened Count reads in the linked guest."""
import argparse
from pathlib import Path
import re

from check_receipt import GEOMETRY


def check(pin):
    rom = (pin / "v6_k3_stripe.z64").read_bytes()
    carrier = (pin / "obj/carrier.bin").read_bytes()
    assert rom.find(carrier) == 0x81000, "wrong carrier ROM base"
    for part, src, _, size in GEOMETRY:
        offset = src - 0x10000000
        start = offset - 0x81000
        assert (0 <= start < start+size <= len(carrier)
                and rom[offset:offset+size] == carrier[start:start+size]), part

    symbols = {}
    for line in (pin / "cpu.nm").read_text().splitlines():
        m = re.fullmatch(r"([a-f0-9]+) ([a-f0-9]+) [a-zA-Z] (\w+)", line)
        if m:
            symbols[m[3]] = int(m[1], 16), int(m[2], 16)
    dis = {}
    for line in (pin / "cpu.lst").read_text().splitlines():
        m = re.match(r"\s*([a-f0-9]+):\s+([a-f0-9]{8})\s+(\S+)\s*(.*)", line)
        if m:
            dis[int(m[1], 16)] = (int(m[2], 16), m[3], m[4])
    # objdump skips trailing all-zero runs. A missing entry is only accepted
    # when the next printed instruction or symbol is beyond the four slots.
    for symbol in ("project_stripe", "sweep", "measure", "finish_pi", "main"):
        start, size = symbols[symbol]
        reads = 0
        for at, (_, op, args) in dis.items():
            if not start <= at < start+size:
                continue
            assert op not in ("madd.s", "msub.s", "nmadd.s", "nmsub.s"), (symbol, hex(at))
            if op == "mfc0" and ("c0_count" in args.lower() or args.split(",")[-1] in ("$9", "9")):
                reads += 1
                assert all(dis.get(at+i*4,(0,))[0] == 0 for i in range(1,5)), hex(at)
        assert reads if symbol != "project_stripe" else reads == 0, symbol
        print(f"{symbol}={start:#010x} bytes={size} hardened_count_reads={reads}")
    vmap, size = symbols["vmap"]
    assert vmap % 8192 == 0 and size >= 0x2940
    assert 0x80000000 < vmap < 0x8027DEC0
    assert re.search(r"Entry point 0x80000400", (pin / "elf-layout.log").read_text())
    for name, offset in (("lookup", 0x940), ("out", 0x1A00), ("x", 0x1D00)):
        print(f"V6VB_{name}={vmap+offset:#010x} cache_index={offset:#06x}")
    print(f"carrier=0x81000 carrier_bytes={len(carrier)} rom_bytes={len(rom)} entry=0x80000400")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin", type=Path)
    check(parser.parse_args().pin)
