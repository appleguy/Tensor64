"""Check selected homes against final NM and disassembly records read on stdin."""
import json
from pathlib import Path
import re
import sys
from homes_v8 import linked, OLD


def check(doc,witness,text):
    nm,listing = text.split("BEGIN_DISASSEMBLY\n")
    syms = linked(nm)
    all_symbols = {line.split()[-1]:int(line.split()[0],16) for line in nm.splitlines()
                   if len(line.split()) in (3,4)}
    def offsets(name,op):
        section = listing.split("<"+name+">:",1)[1].split("\n\n",1)[0]
        return [all_symbols["_gp"]+int(off) for off in
                re.findall(r"\b"+op+r"\s+\w+,(-?\d+)\(gp\)",section)]

    selected, = doc["homes"]
    a = selected["address"]
    assert a==all_symbols["pk_timeout_ticks"]
    assert all_symbols["__boot_consoletype"]==OLD
    assert offsets("jh_timeout_init","lw")==[OLD]
    assert offsets("jh_timeout_init","sw")==[a,a]
    assert offsets("tb_pk_project","lw")==[a]*8
    for home in witness["homes"]:
        name = home["id"]
        assert home["address"]==all_symbols[name]
        if name in syms and syms[name][1]:
            assert syms[name][1]==home["size"]
    for page in doc["pages"]:
        base = page["backing"]
        assert all_symbols[base[:-5]+"end"]-all_symbols[base]==page["size"]
    for symbol,(lo,hi) in zip(("buffer","hp_second"),witness["landings"],strict=True):
        assert syms[symbol][0]==lo and hi-lo<=syms[symbol][1]
    print(hex(a), "eight projection loads and two init stores, SDK load, backing, homes and landings matched")


if __name__=="__main__":
    check(*(json.loads(Path(p).read_text()) for p in sys.argv[1:]),sys.stdin.read())

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
