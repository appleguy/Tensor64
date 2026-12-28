"""Check the on-disk output of the streaming Mac build."""
from pathlib import Path
import json
import re
import struct
import sys

rom = Path("sc64_pi_crossing.z64").read_bytes()
assert len(rom) == 0x480000 and rom[:4] == b"\x80\x37\x12\x40"
assert rom[0x3c:0x3e] != b"ED" and rom[0x3f] == 0
carriers = (b"T64WORK1", b"T64STATUS1", b"cross27", b"sc64_pi_crossing")
rows = tuple(b"CROSS," + name + b"," for name in
             (b"PLAN", b"IMAGE", b"VI", b"CASE", b"PI", b"CHECK", b"PROFILE", b"SKIP", b"END"))
for tag in carriers + rows:
    assert tag in rom[:0x80000], tag
for i, (actual,) in enumerate(struct.iter_unpack(">I", memoryview(rom)[0x80000:])):
    x = (0x4a6f696e + i * 0x9e3779b1) & 0xffffffff
    assert actual == x ^ (x >> 16), i
assert i + 1 == 1048576

listing = Path("cpu.lst").read_text()
symbols = Path("cpu.nm").read_text()


def symbol(name):
    match = re.search(rf"^([0-9a-f]+) (?:[0-9a-f]+ )?\w {name}$", symbols, re.M)
    assert match, name
    return int(match[1], 16)


measure = listing.split("<measure>:\n", 1)[1].split("\n\n", 1)[0]
assert not re.search(r"\b(?:jalr?|bal)\b", measure)
assert "mfc0" in measure and "0xa460" in measure
for forbidden in ("debug_init_sdfs", "rsp_load", "rsp_run"):
    assert not re.search(rf" {forbidden}$", symbols, re.M)
assert symbol("end") < 0x805ff800
assert re.search(r"CROSS,HOST,cases=108,fragments=144,words=\d+,guards=ok,wrap=ok,timeout=ok,error=ok,order=ok",
                 Path("host.log").read_text())
print(json.dumps({"rom_bytes": len(rom), "verified_words": i+1, "main": hex(symbol("main")),
                  "measure": hex(symbol("measure")), "bss_end": hex(symbol("__bss_end")),
                  "end": hex(symbol("end")), "markers": {t.decode(): rom.index(t) for t in carriers}},
                 sort_keys=True))


if sys.argv[1:] == ["--ares"]:
    # Independently replay the boot fallback at the wire format boundary.
    lines = [line for line in Path("ares.log").read_text().splitlines()
             if line.startswith("CROSS,")]
    receipt = iter(lines)
    assert next(receipt) == ("CROSS,PLAN,passes=4,geometries=9,cases=108,"
                             "dram=0x00600000,guard=2048,page=131072")
    assert next(receipt) == ("CROSS,IMAGE,mode=fallback,boot=0x03071240,tuned=0x000f0028,"
                             "fast_raw=0x00000000,trace_raw=0x00000000,ok=1")
    vi = next(receipt)
    assert vi.startswith("CROSS,VI,") and ",width=320," in vi
    base = int(vi.split("origin=")[1].split(",")[0], 16)
    assert 0 < base < 0x5ff800 - 320*512*4
    shapes = ((27648,20480),(27648,13312),(27648,6144),(18432,8192),(18432,10240),
              (26880,1280),(26880,24832),(27648,4096),(52224,4096))
    orders = (("plain","cross","split"),("split","plain","cross"),
              ("cross","plain","split"),("split","cross","plain"))
    lengths = []
    words = 0
    for case in range(108):
        pass_id, offset = divmod(case, 27)
        shape, arm = divmod(offset, 3)
        arm = orders[pass_id][arm]
        shape = shape if pass_id < 2 else 8-shape
        width, left = shapes[shape]
        seam = (0x10100000, 0x10200000, 0x10200000, 0x10100000)[pass_id]
        cart = seam - left - (65536 if arm == "plain" else 0)
        count = 2 if arm == "split" else 1
        assert next(receipt) == (f"CROSS,CASE,id={case},pass={pass_id},shape={shape},arm={arm},"
                                 f"cart=0x{cart:08x},dram=0x00600000,bytes={width},"
                                 f"left={left},seam=0x{seam:08x},fragments={count}")
        if arm == "cross":
            assert next(receipt) == f"CROSS,SKIP,id={case},reason=boot_timing"
            continue
        last = None
        for part in range(count):
            row = next(receipt)
            size = width if count == 1 else left if part == 0 else width-left
            off = left if part else 0
            prefix = (f"CROSS,PI,id={case},part={part},cart=0x{cart+off:08x},"
                      f"dram=0x{0x600000+off:08x},bytes={size},")
            assert row.startswith(prefix)
            fields = dict(field.split("=") for field in row[len(prefix):].split(","))
            assert tuple(fields) == ("launch_lo","len_lo","launch_hi","poll_lo","status",
                                     "seen_busy","first_busy_lo","last_busy_lo","status_hi",
                                     "final","idle","join_hi")
            f = {k: int(v, 0) for k, v in fields.items()}
            clock = ["launch_lo","len_lo","launch_hi","poll_lo"]
            assert f["seen_busy"] == bool(f["status"] & 3)
            if f["seen_busy"]:
                assert f["first_busy_lo"] == f["poll_lo"]
                clock += ["first_busy_lo","last_busy_lo"]
            else:
                assert f["first_busy_lo"] == f["last_busy_lo"] == 0
            clock += ["status_hi","join_hi"]
            offsets = [(f[k]-f["launch_lo"]) & 0xffffffff for k in clock]
            assert offsets == sorted(offsets) and offsets[-1] < 12_000_000
            assert f["idle"] == 1 and not f["final"] & 7
            if last is not None:
                assert (f["launch_lo"] - last) & 0xffffffff < 12_000_000
            last = f["join_hi"]
            lengths.append(len(row))
        words += width // 4
        assert next(receipt) == (f"CROSS,CHECK,id={case},words={width//4},bad=0,before=0,after=0,ok=1")
        assert next(receipt) == (f"CROSS,PROFILE,id={case},boot=0x03071240,data=0x03071240,"
                                 "restored=0x03071240,fast_on=0x00000000,fast_end=0x00000000,"
                                 "fast_off=0x00000000,ok=1")
    assert next(receipt) == "CROSS,END,mode=fallback,cases=72,skips=36,errors=0"
    assert next(receipt, None) is None and len(lengths) == 108
    print(json.dumps({"ares_cases":72, "ares_skips":36, "ares_fragments":len(lengths),
                      "ares_words":words, "max_pi_row_bytes":max(lengths), "vi_origin":hex(base)},
                     sort_keys=True))
