"""Compare the allocated sections, instruction changes and symbols of the b10 pair."""

from base64 import b64decode
import json
from pathlib import Path
from struct import iter_unpack, unpack_from
import sys


def image(folder, stem):
    path = Path(folder)/"build"/stem
    elf = path.with_suffix(".elf").read_bytes()
    assert elf[:6]==b"\x7fELF\x01\x02"
    hdr = unpack_from(">16sHHIIIIIHHHHHH", elf)
    raw = [unpack_from(">10I", elf, hdr[6]+i*hdr[11]) for i in range(hdr[12])]
    start,size = raw[hdr[13]][4:6]
    names = elf[start:start+size]
    sections = {names[name:].split(b"\0",1)[0].decode():
                (addr,size,None if kind==8 else elf[offset:offset+size])
                for name,kind,flags,addr,offset,size,*_ in raw if flags&2}
    nm = path.with_suffix(".nm").read_text()
    symbols = {}
    for line in nm.splitlines():
        fields = line.split()
        if len(fields) in (3,4):
            symbols[fields[-1]] = (int(fields[0],16),int(fields[1],16) if len(fields)==4 else 0)
    return sections,symbols


def main(control, moved, plan_data):
    before,old = image(control,"tinybrain_joint_b10")
    after,new = image(moved,"tinybrain_joint_b10_moved")
    plan = json.loads(b64decode(plan_data))
    planned = {row["id"]:row for row in plan["state"]}
    assert old.keys()==new.keys()
    for key in old:
        if key in planned:
            row = planned[key]
            assert old[key]==(row["existing"],row["size"]) and new[key]==(row["address"],row["size"])
            print(key,f"{old[key][0]:08x} → {new[key][0]:08x}",row["size"])
        else:
            assert old[key]==new[key], (key,old[key],new[key])
    assert before.keys()==after.keys()
    for name,(address,size,data) in before.items():
        new_addr,new_size,new_data = after[name]
        assert (address,size)==(new_addr,new_size),name
        if name==".rodata":
            data = data.replace(b"TBJK",b"TBJM").replace(b"tbjk29",b"tbjm29")
        if name!=".text":
            assert data==new_data,name
            continue
        counts = {key:0 for key in planned}
        for i,((a,),(b,)) in enumerate(zip(iter_unpack(">I",data),iter_unpack(">I",new_data),strict=True)):
            if a==b:
                continue
            assert a>>16==b>>16,(hex(address+4*i),hex(a),hex(b))
            lo = a&0xffff
            owners = [key for key,row in planned.items()
                      if (row["existing"]&0xffff)<=lo<(row["existing"]&0xffff)+row["size"]
                      and (lo+row["address"]-row["existing"])&0xffff==b&0xffff]
            assert len(owners)==1,(hex(address+4*i),hex(a),hex(b))
            counts[owners[0]]+=1
        assert all(counts.values())
        print(".text identical extent",f"{address:08x}",size,"address immediates changed",counts)
    for key in ("buffer","hp_second","scratch","v8c_hp","v8c_ahead","pk_timeout_ticks","__bss_end"):
        if key in new:
            address,size = new[key]
            print(key,f"[{address:08x},{address+size:08x})")
    print("all other symbol addresses, allocations, opcodes and allocated data match after tag normalization")


if __name__=="__main__":
    main(*sys.argv[1:])

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
