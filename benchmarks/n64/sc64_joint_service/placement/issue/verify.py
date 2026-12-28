"""Inspect the independent issue ROM and register-level timing paths."""
from pathlib import Path
import json
import re
import struct

rom = Path("sc64_pi_issue.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
tags = (b"T64WORK1", b"T64STATUS1", b"issue27", b"sc64_pi_issue")
for tag in tags + tuple(b"ISSUE," + row + b"," for row in
                        (b"PLAN", b"IMAGE", b"VI", b"CASE", b"TIME",
                         b"CHECK", b"PROFILE", b"SKIP", b"END")):
    assert tag in rom[:0x80000], tag
for i, (value,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    x = (0x4a6f696e + i*0x9e3779b1) & 0xffffffff
    assert value == x ^ (x >> 16), i
assert i + 1 == 1048576

symbols = Path("cpu.nm").read_text()
listing = Path("cpu.lst").read_text()


def symbol(name):
    m = re.search(rf"^([0-9a-f]+) (?:[0-9a-f]+ )?\w {name}$", symbols, re.M)
    assert m, name
    return int(m[1], 16)


def instructions(name):
    body = listing.split(f"<{name}>:\n", 1)[1].split("\n\n", 1)[0]
    return [(int(pc,16), op, args) for pc, op, args in
            re.findall(r"^([0-9a-f]+):\s+[0-9a-f]{8}\s+(\w+)[ \t]*([^\n]*)", body, re.M)]


window = instructions("run_window")
alu = instructions("alu_block")
back = next(i for i, (_, op, _) in enumerate(alu) if op == "bnez")
loop_start = int(alu[back][2].split(",")[1].split()[0],16)
loop = [op for pc, op, _ in alu if loop_start <= pc <= alu[back][0]+4]
assert loop == "addu sll srl or xor addu sll srl or xor addu addiu bnez xor".split(), loop
assert all("<alu_block>" in args for _, op, args in window if op in ("jal","jalr","bal"))
# The direct branch skips the LUT load and converges on the same sentinel
# check and three stores. The second owner uses its own LEN after STATUS ACK.
start = symbol("run_window")
code = {pc-start: (op, args) for pc, op, args in window}
assert code[0x14] == ("mfc0", "t3,c0_count")
assert code[0x88][0] == "beqz" and f"{start+0xa8:x}" in code[0x88][1]
assert code[0xa0] == ("lw", "a2,0(a2)")
assert code[0xa8][0] == "beq"
assert [code[i] for i in (0xb4,0xb8,0xc0)] == [
    ("sw","v1,0(v0)"), ("sw","a2,4(v0)"), ("sw","v1,12(v0)")]
assert [code[i] for i in (0x210,0x21c,0x224,0x230)] == [
    ("sw","v1,16(v0)"), ("sw","v1,0(v0)"), ("sw","v1,4(v0)"), ("sw","v1,12(v0)")]
for name in ("debug_init_sdfs", "rsp_load", "rsp_run"):
    assert not re.search(rf" {name}$", symbols, re.M)
assert symbol("end") < 0x805ff800 and symbol("lut") % 16 == 0

host = Path("host.log").read_text()
assert ("ISSUE,HOST,cases=60,samples=960,skips=16,fragments=1408,words=6193152,"
        "digest=0xf08404f9,wrap=ok,guards=ok,join_error=ok,sentinel=ok") in host, host
print(json.dumps({"rom_bytes":len(rom), "verified_words":i+1, "lut":hex(symbol("lut")),
                  "alu_block":hex(symbol("alu_block")), "alu_loop":hex(loop_start),
                  "run_window":hex(symbol("run_window")), "main":hex(symbol("main")),
                  "bss_end":hex(symbol("__bss_end")), "end":hex(symbol("end")),
                  "markers":{tag.decode():rom.index(tag) for tag in tags}}, sort_keys=True))
