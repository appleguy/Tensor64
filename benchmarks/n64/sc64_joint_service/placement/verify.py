"""Verify the linked, independently packaged PI-only guest, without device access."""
from pathlib import Path
import json
import re
import struct

rom = Path("sc64_pi_placement.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
header = rom[:0x80000]
for tag in (b"T64WORK1", b"T64STATUS1", b"place27", b"sc64_pi_placement",
            b"PLACE,VI,", b"PLACE,TIME,", b"PLACE,END,"):
    assert tag in header, tag
assert b"Tensor64 N1.z64" not in header and b"MIX,CASE," not in header
for i, (v,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    x = (0x4a6f696e + i * 0x9e3779b1) & 0xffffffff
    if v != (x ^ (x >> 16)):
        raise ValueError(f"bad payload word {i}")
assert i + 1 == 1048576

listing = Path("cpu.lst").read_text()
train = listing.split("<pi_train>:\n", 1)[1].split("\n\n", 1)[0]
assert not re.search(r"\b(?:jalr?|bal)\b", train)
assert "mfc0" in train and "0xa440" in train and re.search(r"\bxor\b", train)
symbols = Path("cpu.nm").read_text()
for name in ("main", "t64_crash_recovery_install", "t64_status_init",
             "debug_init_usblog", "sc64aux_poll", "pi_train"):
    assert re.search(rf" {name}$", symbols, re.M), name
assert "PLACE,HOST,cases=16,fragments=2560,phases=ok,seam=ok,guards=ok,wrap=ok,error=ok,timeout=ok" in Path("host.log").read_text()
print(json.dumps({"rom_bytes":len(rom), "verified_words":i+1, "train_calls":0,
                  "tag_offsets":{tag.decode():rom.index(tag) for tag in (b"T64WORK1", b"T64STATUS1")},
                  "host_cases":16, "host_fragments":2560}, sort_keys=True))
