"""Offline proof of the two linked combine loops and immutable synthetic payload."""
from pathlib import Path
import json
import re
import struct
import sys

# Direct-c128 ELF, 0x8001917c through the branch delay store at 0x800191f0.
reference = [int(x,16) for x in """
44802800 2443d760 24630c00 c4694c10 c4684c14 c4674c18 c4664c1c 2462f400 00000000
c4402800 c4423400 460048c2 00000000 c4414000 c4404c00 c4440000 24420004
46024082 00000000 460518c0 46013842 00000000 46031080 46003002 00000000
46020840 46010000 46002000 1462ffec e440fffc
""".split()]


def instructions(listing):
    return {int(addr,16):int(value,16) for addr,value in
            re.findall(r"^([0-9a-f]+):\s+([0-9a-f]{8})\s",listing,re.M)}


if sys.argv[1:2] == ["--reference"]:
    words = instructions(Path(sys.argv[2]).read_text())
    assert reference == [words[pc] for pc in range(0x8001917c,0x800191f4,4)]
    print("Direct-c128 reference 9+21 exact words")
    raise SystemExit(0)

rom = Path("sc64_pi_combine.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
for tag in (b"T64WORK1", b"T64STATUS1", b"comb27", b"sc64_pi_combine",
            b"COMB,IMAGE,", b"COMB,PLAN,", b"COMB,ARM,", b"COMB,VI,", b"COMB,TIME,",
            b"COMB,SPAN,", b"COMB,PI,", b"COMB,CHECK,", b"COMB,PROFILE,", b"COMB,END,"):
    assert tag in rom[:0x80000], tag
for i, (v,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    x = (0x4a6f696e + i*0x9e3779b1) & 0xffffffff
    assert v == x ^ (x >> 16), i
assert i + 1 == 1048576

listing = Path("cpu.lst").read_text()
symbols = Path("cpu.nm").read_text()
for name in ("main", "t64_crash_recovery_install", "t64_status_init", "debug_init_usblog",
             "sc64aux_poll", "measure", "wide_vblank", "__wrap_register_VI_handler"):
    assert re.search(rf" {name}$", symbols, re.M), name
assert "debug_init_sdfs" not in symbols
assert "<__wrap_register_VI_handler>" in listing.split("<display_init>:\n")[1].split("\n\n")[0]

linked = instructions(listing)
bodies = {}
for name,delta in (("combine_orig",0),("combine_shift",16)):
    fn = int(re.search(rf"^(\w+) .* {name}$",symbols,re.M)[1],16)
    body = fn + 40
    assert body % 32 == 0
    expected = reference[:]
    for ix in (0,1,4,5):
        expected[9+ix] += delta
    assert [linked[fn+4+4*j] for j in range(30)] == expected
    assert linked[fn] == 0x00801025 and linked[body+84] == 0x03e00008
    assert struct.pack(">30I",*expected) in rom[:0x80000]
    bodies[name] = hex(body)

# The repeated poll reads only PI_STATUS. Both Count-bracketed calls use
# identical instruction words. The overlap branch returns to the first poll.
measure = int(re.search(r"^(\w+) .* measure$",symbols,re.M)[1],16)
def op(offset):
    return linked[measure+offset]


assert op(0x44) == 0xac46000c and op(0x60) == 0x8c4b0010
assert [op(i) for i in range(0x80,0xa8,4)] == [
    0x8d460010,0x30c30003,0x10600007,0,0x00402025,0x40024800,0x00471823,
    0x0069182b,0x1460fff7,0]
assert op(0xbc) == 0xad220010
assert op(0x50) == 0x10a2002d and op(0x148) == 0x1000ffc3
for start in (0x118,0x154):
    assert [op(start+n) for n in range(0,24,4)] == [
        0x40034800,0x8fa40064,0x8fa2005c,0x0040f809,0xafa30020,0x40024800]
events = {key:hex(measure+offset) for key,offset in {
    "len":0x44,"first_status":0x60,"busy_poll":0x80,"ack":0xbc,
    "overlap_lo":0x118,"overlap_hi":0x12c,"other_lo":0x154,"other_hi":0x168
}.items()}
host = Path("host.log").read_text()
assert ("COMB,HOST,cases=64,requests=56,bytes=1261568,combines=40,outputs=30720,"
        "reverse_diff=173,guards=ok,wrap=ok,timeout=ok,error=ok,order=ok") in host
print(json.dumps({"rom_bytes":len(rom),"verified_words":i+1,"body":bodies,
                  "events":events,"cached_poll_loads":0,
                  "matched_setup_words":9,"matched_body_words":21,"displacements_changed":4,
                  "tags":{k.decode():rom.index(k) for k in (b"T64STATUS1",b"T64WORK1")},
                  "host_cases":64,"host_requests":56,"host_outputs":30720,
                  "host_reverse_diff":173}, sort_keys=True))
