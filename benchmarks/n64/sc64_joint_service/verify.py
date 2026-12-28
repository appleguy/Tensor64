"""Run in the build directory on the toolchain host. No device access."""
from pathlib import Path
import json
import re
import struct

rom = Path("sc64_joint_service.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0, "unexpected save metadata"
for tag in (b"T64WORK1", b"T64STATUS1", b"joint27", b"sc64_joint_service",
            b"JOINT,PLAN,", b"JOINT,END,", b"MIX,CASE,", b"Tensor64 N1.z64"):
    assert tag in rom[:0x80000], tag
for i, (actual,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    v = (0x4a6f696e + i * 0x9e3779b1) & 0xffffffff
    if actual != (v ^ (v >> 16)):
        raise ValueError(f"bad payload word {i}")
assert i + 1 == 1048576

listing = Path("cpu.lst").read_text()
symbols = Path("cpu.nm").read_text()
for name in ("main", "t64_crash_recovery_install", "t64_status_init",
             "debug_init_usblog", "sc64aux_poll", "pi_train"):
    assert re.search(rf" {name}$", symbols, re.M), name
train = listing.split("<pi_train>:\n", 1)[1].split("\n\n", 1)[0]
assert not re.search(r"\b(?:jalr?|bal)\b", train), "unexpected call in PI issue loop"
assert "mfc0" in train
assert "JOINT,HOST,cases=10,jobs=16,fragments=1280,poison=ok,guards=ok,wrap=ok,error=ok,timeout=ok" in Path("host.log").read_text()
print(json.dumps({"rom_bytes":len(rom), "verified_words":i+1, "train_calls":0,
                  "tag_offsets":{tag.decode():rom.index(tag) for tag in (b"T64WORK1", b"T64STATUS1")},
                  "host_cases":10, "host_fragments":1280}, sort_keys=True))
