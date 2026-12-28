"""Check the packaged overlay and guest symbols without a cartridge."""
from pathlib import Path
import json
import re

rom = Path("sol5_submit_v1.z64").read_bytes()
assert rom[:4] == bytes.fromhex("80371240")
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
for tag in (b"T64WORK1", b"T64STATUS1", b"sol5sub27", b"SUBMIT,PLAN,", b"SUBMIT,END,"):
    assert tag in rom
sections = {section: Path(f"obj/rsp_{section}.bin").read_bytes() for section in ("text", "data")}
symbols = Path("cpu.nm").read_text()
def symbol(name):
    m = re.search(rf"^([0-9a-f]+) (?:[0-9a-f]+ )?\w {name}(?:\.isra\.\d+)?$", symbols, re.M)
    assert m, name
    return int(m[1], 16)
for section, data in sections.items():
    prefix = "rsp_sol5_submit_" + section
    assert data and data in rom and len(data) == symbol(prefix + "_end") - symbol(prefix + "_start")
    assert len(data) <= 4096
assert not re.search(r" debug_init_sdfs$", symbols, re.M)
assert "SUBMIT,HOST,cases=16,samples=128,dots=16384,scores=3072,corruption=ok" in Path("host.log").read_text()
print(json.dumps({"bytes": len(rom), "imem": len(sections["text"]), "dmem": len(sections["data"]),
                  **{name:hex(symbol(name)) for name in ("main","run","attention","scale_output",
                                                         "weights","kv","output","cpu","end")}},
                 sort_keys=True))
