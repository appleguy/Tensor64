"""Read-only TBQT linked audit and Ares summary. Uses the sealed Mac build in place."""
import json
import statistics
import subprocess

import tile_receipt

# Execute on the build host. Only scalar results and receipt fields come back.
LINK = r"""
import json
from pathlib import Path
from struct import unpack_from
from subprocess import check_output
import sys

name = sys.argv[1]
rom_file = Path(name+".z64")
elf_file = Path("obj",name+".elf")
rom = rom_file.read_bytes()
elf = elf_file.read_bytes()
assert elf[:6] == b"\x7fELF\x01\x02"
pins = check_output(["zhash",str(rom_file),str(elf_file)],text=True).splitlines()
assert [row.split()[0] for row in pins] == [
    "4f0077f791c61a6b91b70baa49baa0cf5d196dba5a71d9b714154aa242051cdf",
    "620abafcd23d9d5414e036efa7b269a3d47c50c7cdb1dc7d1473f08581a31a4d"]
assert not rom_file.stat().st_mode & 0o222
table = unpack_from(">I",elf,28)[0]
size,n = unpack_from(">HH",elf,42)
loads = [unpack_from(">8I",elf,table+i*size) for i in range(n)]
symbols = {}
for row in Path("cpu.nm").read_text().splitlines():
    items = row.split()
    if len(items) in (3,4):
        symbols[items[-1]] = int(items[0],16), int(items[1],16) if len(items)==4 else 0

def linked(start, length):
    offset, = [off+start-va for kind,off,va,_,sz,*_ in loads
               if kind==1 and va<=start and start+length<=va+sz]
    return elf[offset:offset+length]

def words(blob):
    return unpack_from(">%dI"%(len(blob)//4), blob)

images = {}
for image in ("tb_pk_q4","tb_pk_q6","qt4","qt6","tb_pk_ap","qt_ap"):
    start,end = [symbols[image+s][0] for s in ("_start","_end")]
    addr = 0x800 if image.endswith("_ap") else 0
    pc = 0 if image=="tb_pk_q4" else max(addr,0x20)
    blob = linked(start,end-start)
    native = (Path("../v6-consumer-v1-20261227/obj", image[-2:]+".bin")
              if image.startswith("tb_pk_q") else Path("obj",image+".bin"))
    assert blob == native.read_bytes() and rom.count(blob)==1
    assert start%8==0 and len(blob)%8==0 and 0<len(blob)<=2048
    assert addr<=pc<addr+len(blob)
    images[image] = dict(start=hex(start),end=hex(end),size=len(blob),
                         imem=hex(addr),pc=hex(pc),rom_offset=hex(rom.index(blob)))

def ap(image):
    return words(linked(symbols[image+"_start"][0],images[image]["size"]))

changes = [(hex(i*4),hex(a),hex(b)) for i,(a,b) in enumerate(zip(ap("tb_pk_ap"),ap("qt_ap"))) if a!=b]
assert changes == [("0x60","0x16800013","0x13000013"),("0x1e0","0x1680ff9f","0x1300ff9f")]
for table,length in (("qt4_k",16),("qt6_k",32)):
    addr,n = symbols[table]
    assert n==length and addr%16==0 and linked(addr,n) in rom

# Inspect linked instructions rather than the disassembler's abbreviated NOP runs.
calls = {"main":("t64_crash_recovery_install","t64_status_init","debug_init_usblog",
                 "tb_pk_prepare","tb_pk_project","tb_pk_prepare_rsp","finish_guest"),
         "finish_guest":("tb_pk_drain","sc64aux_poll","sc64aux_prepare_recovery_io")}
cpu = {}
for func in ("main","observed_wait","tb_pk_project","tb_pk_prepare_rsp","tb_pk_drain","finish_guest"):
    start,n = symbols[func]
    ops = words(linked(start,n))
    stamps = [i for i,x in enumerate(ops) if x&0xffe0ffff==0x40004800]
    assert all(ops[i+1:i+5]==(0,0,0,0) for i in stamps)
    sites = {}
    for target in calls.get(func,()):
        jal = 0x0c000000 | ((symbols[target][0]>>2)&0x03ffffff)
        sites[target] = [hex(start+4*i) for i,x in enumerate(ops) if x==jal]
        assert sites[target]
    cpu[func] = dict(start=hex(start),end=hex(start+n),count_nop4=len(stamps),calls=sites)
assert sum(v["count_nop4"] for v in cpu.values()) == 27
host = Path("host-test.log").read_text().strip()
assert host=="TBQT,HOST,cases=24,raw=8256,bad=0"
print(json.dumps(dict(images=images,changes=changes,cpu=cpu,host=host,pins=pins)))
"""


def summarize(parsed):
    cases = parsed["cases"]
    groups = {}
    names = ("gup4", "dn4", "dn6", "head104", "tail72", "q4")
    for j, name in enumerate(names):
        rows = cases[4*j:4*j+4]
        def arm(code):
            pair = [r for r in rows if r["arm"] == code]
            waits = [w for r in pair for w in r["waits"]]
            values = {k: statistics.mean(r[k] for r in pair) for k in
                      ("prep", "asp", "drain", "t0", "warm")}
            values["cpu_first_sum"] = values["prep"] + values["t0"] + values["drain"]
            values["observed"] = {k: statistics.mean(w[k] for w in waits) for k in
                                  ("n", "busy", "sum", "lower", "dma", "ready", "dsum",
                                   "fold", "final", "other")}
            return values
        diff = [rows[n]["warm"]-rows[c]["warm"] for c,n in ((0,1),(3,2))]
        groups[name] = dict(c=arm("c"), n=arm("n"), paired_warm_n_minus_c=diff)
    return dict(groups=groups, raw=sum(r["raw"] for r in cases),
                timed_outputs=sum(5*r["rows"] for r in cases),
                postflight_outputs=sum(r["rows"] for r in cases))


if __name__ == "__main__":
    from run_tiles import BUILD, NAME

    remote = ["fleet-ssh","-C",BUILD,"mac.local"]
    audit = json.loads(subprocess.check_output(
        remote+["python3","-B","-",NAME],input=LINK,text=True))
    parsed = tile_receipt.validate(subprocess.check_output(
        remote+["cat","ares-test.log"],text=True),physical=False)
    print(json.dumps(dict(link=audit, basis="Ares Count only", terminal=parsed["terminal"],
                          **summarize(parsed)), indent=2))
