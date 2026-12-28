"""Inspect optimized c128 ELFs and estimate down-store line reuse for test routes.
Only runs when explicitly requested by test_shift_expert_ids.py check.
"""
from collections import Counter
import json
from pathlib import Path
import re
import struct
import sys


def allocated(path):
    """Big-endian ELF32 sections that occupy target memory, including BSS sizes."""
    data = path.read_bytes()
    assert data[:6] == b"\x7fELF\x01\x02"
    off, stride, n, table = struct.unpack_from(">I10xHHH",data,32)
    sections = [struct.unpack_from(">10I",data,off+i*stride) for i in range(n)]
    names = sections[table][4]
    out = {}
    for name,kind,flags,addr,offset,size,*_ in sections:
        if flags & 2:
            label = data[names+name:].split(b"\0",1)[0].decode()
            out[label] = (addr,size,None if kind == 8 else data[offset:offset+size])
    return out


def compare(name, support):
    path = Path("obj",name)
    original = allocated(path.with_suffix(".elf"))
    assert original == allocated(support / (name+".elf")), "default mapping or bytes changed"
    alternate = allocated(Path("obj",name+"_shift.elf"))
    addr,size,base = original.pop(".text")
    addr2,size2,shift = alternate.pop(".text")
    assert original == alternate and (addr,size) == (addr2,size2)
    changes = {}
    for i in range(0,size,4):
        a,b = (int.from_bytes(blob[i:i+4],"big") for blob in (base,shift))
        if a != b:
            assert a >> 16 == b >> 16
            changes[hex(addr+i)] = (a >> 26,a & 65535,b & 65535)
    # MIPS opcodes lw, sw, addiu, lwc1. All edits are signed 16-bit immediates.
    assert Counter(changes.values()) == Counter(
        [(35,22528+i,10240+i) for i in (0,4,8,12,0)] +
        [(43,22528,10240),(9,10240,10256)] +
        [(49,10240+3072*r,10256+3072*r) for r in range(4)])
    nm = path.with_suffix(".nm").read_text()
    def symbol(key):
        return tuple(int(x,16) for x in re.search(
            rf"^(\w+) (\w+) \w {key}$",nm,re.M).groups())
    tile,span = symbol("tile")
    buffer,_ = symbol("buffer")
    assert span == 32 * 22560
    return {"same_as_archived":True,"tile":hex(tile),"buffer":hex(buffer),
            "tile_bytes":span,"row_bytes":span//32,"text_bytes":size,"changes":changes}


def routes():
    controls = []
    for target in ("direct","cache"):
        for layout in ("base","shift"):
            tag = target+"_"+layout
            assert "TB_TEST,synthetic,PASS" in Path(f"obj/test_core_{tag}.log").read_text()
            if target == "cache":
                assert "TB_TEST,headcache,PASS" in Path(f"obj/test_head_cache_{tag}.log").read_text()
            controls.append(Path(f"obj/test_shift_expert_ids_{tag}.log").read_text())
    assert len(set(controls)) == 1
    for line in controls[0].splitlines():
        _,count,shared,ids,reverse = line.split(",")
        assert len(ids) == int(count)*4
        yield (count+("_shared" if int(shared) else "_mixed"),
               [ids[i:i+4] for i in range(0,len(ids),4)],int(reverse))


def store_misses(groups,tile,buffer,shift):
    """Output-allocate misses only, 512 direct mapped slots of 16 bytes each.

    Between adjacent down stores for one token, all active up vectors and all
    other outputs intervene. Every token sees the current weight row. Earlier
    stores also see the previous weight row via later active tokens. This is
    independent of the instruction ordering within the dot. Omit job arrays,
    stack spills, DMA and all other traffic. Sweep all 32-byte GGUF skews.
    """
    def mask(first,n):
        slots = ((1 << n)-1) << (first % 512)
        return (slots | (slots >> 512)) & ((1 << 512)-1)
    misses = [0]*16
    for active in groups:
        up = 0
        output = []
        for t,r in active:
            row = (tile + 22560*t)//16
            up |= mask(row+8192//16,128)
            output.append(row+(10240+shift+3072*r)//16)
        aliases = Counter(x%512 for x in output)
        for index,start in enumerate(output):
            for line in range(192):
                slot = (start+line)%512
                if (up >> slot)&1 or aliases[start%512] > 1:
                    misses = [m+4 for m in misses]
                    continue
                # Four stores to this output line. The first is compulsory.
                # All four belong to one 192-row band, stride 544 B = 34 lines.
                first = buffer//16+(line%48)*4*34
                lo = first + (0 if index+1<len(output) else 34)
                for skew in range(16):
                    # The last three rows' weight intervals are disjoint.
                    # Non-final jobs also see the preceding row of each pair.
                    k = (slot-lo-2*skew)%512
                    extra = k < (first + 4*34-lo)
                    if index+1<len(output) and 34<=k<102:
                        extra += 1
                    misses[skew] += 1+extra
    return misses


def active_jobs(rows):
    return [[(t,s.index(e)) for t,s in enumerate(rows) if e in s]
            for e in sorted(set("".join(rows)))]


def deltas(rows,layout):
    args = (active_jobs(rows),int(layout["tile"],16),int(layout["buffer"],16))
    orig,new = (store_misses(*args,shift) for shift in (0,16))
    return [orig[0],new[0]],[b-a for a,b in zip(orig,new)]


def main():
    links = {k:compare(k,Path(sys.argv[1])) for k in ("tinybrain","headcache")}
    result = {"linked":links,"host":{},"prefix_sensitivity":{}}
    for key,rows,reverse in routes():
        per = {"reverse_changed":reverse,"rows":len(rows),"stores":len(rows)*768*4,
               "active_experts":len(active_jobs(rows))}
        for name,layout in links.items():
            aligned,delta = deltas(rows,layout)
            per[name] = {"aligned":aligned,"shift_delta_by_skew":delta,
                         "min":min(delta),"max":max(delta)}
        result["host"][key] = per
        if len(rows) == 32:
            # These are hypothetical prefixes of measured synthetic routes.
            # Tile/buffer relative D-cache indices match between both links.
            assert len({(int(v["tile"],16)-int(v["buffer"],16))%8192
                        for v in links.values()}) == 1
            cases = [(d,n,k*32) for n in range(2,33)
                     for k,d in enumerate(deltas(rows[:n],links["tinybrain"])[1])]
            result["prefix_sensitivity"][key] = {
                "min_delta_rows_skew":min(cases),"max_delta_rows_skew":max(cases),
                "increases":sum(d>0 for d,_,_ in cases),"cases":len(cases)}
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
