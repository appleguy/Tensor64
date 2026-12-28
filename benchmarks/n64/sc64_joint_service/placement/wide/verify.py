"""Read the final wide guest, linked ELF listing and host run. No device access."""
from pathlib import Path
import json
import re
import struct

rom = Path("sc64_pi_wide.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
for tag in (b"T64WORK1", b"T64STATUS1", b"wide27", b"sc64_pi_wide",
            b"WIDE,VI,", b"WIDE,TIME,", b"WIDE,CHECK,", b"WIDE,END,"):
    assert tag in rom[:0x80000], tag
for i, (v,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    x = (0x4a6f696e + i * 0x9e3779b1) & 0xffffffff
    if v != (x ^ (x >> 16)):
        raise ValueError(f"bad payload word {i}")
assert i+1 == 1048576

listing = Path("cpu.lst").read_text()
symbols = Path("cpu.nm").read_text()
for name in ("main", "t64_crash_recovery_install", "t64_status_init", "debug_init_usblog",
             "sc64aux_poll", "pi_train", "wide_vblank", "__wrap_register_VI_handler"):
    assert re.search(rf" {name}$", symbols, re.M), name
assert "debug_init_sdfs" not in symbols
train = listing.split("<pi_train>:\n", 1)[1].split("\n\n", 1)[0]
assert not re.search(r"\b(?:jalr?|bal)\b", train)
assert "mfc0" in train and "0xa440" in train
poll = re.search(r"^([0-9a-f]+):\s+\w+\s+lw\s+\w+,16\(a3\)\n"
                 r".*?^\w+:\s+\w+\s+bnez\s+\w+,\1 ", train, re.M | re.S)
assert poll, "could not identify the backward PI_STATUS poll"
assert re.findall(r"\b\w+\s+\w+,(-?\d+\(\w+\))", poll[0]) == ["16(a3)"]
assert "subu" in poll[0] and "sltu" in poll[0]
display = listing.split("<display_init>:\n", 1)[1].split("\n\n", 1)[0]
assert "<__wrap_register_VI_handler>" in display
assert "WIDE,HOST,cases=72,fragments=2688,rotation=ok,frame=ok,restore=ok,guards=ok,wrap=ok,error=ok,timeout=ok" in Path("host.log").read_text()
print(json.dumps({"rom_bytes":len(rom), "verified_words":i+1, "train_calls":0,
                  "busy_poll_pc":poll[1], "cached_poll_loads":0,
                  "tag_offsets":{tag.decode():rom.index(tag) for tag in (b"T64WORK1", b"T64STATUS1")},
                  "host_cases":72, "host_fragments":2688}, sort_keys=True))
