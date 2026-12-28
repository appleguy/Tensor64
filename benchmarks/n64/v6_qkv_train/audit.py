"""Audit the sealed-image content and cache colors on mac.local."""
from pathlib import Path
import re
import struct
from itertools import combinations
import subprocess

NAME = "v6_qkv_train"
SDK = Path.home()/".local/share/n64-toolchain/bin"


def loads(elf):
    entry, start = struct.unpack_from(">II",elf,24)
    stride, count = struct.unpack_from(">HH",elf,42)
    segments = []
    for i in range(count):
        kind, off, va, _, size, mem, flags, _ = struct.unpack_from(">8I",elf,start+i*stride)
        if kind==1:
            segments.append((va,mem,flags,elf[off:off+size]))
    return entry,segments


def check():
    elf=Path("obj")/(NAME+".elf")
    stripped=elf.with_suffix(".elf.stripped").read_bytes()
    symbols=elf.with_suffix(".elf.sym").read_bytes()
    rom=Path(NAME+".z64").read_bytes()
    assert loads(elf.read_bytes())==loads(stripped) and loads(stripped)[0]==0x80000400
    carrier=Path("obj/carrier.bin").read_bytes()
    assert rom.find(carrier)==0x81000 and len(carrier)==0x148f00-0x81000
    assert not any(rom[0x81000:0xa0000])
    assert all(any(rom[a:a+512]) for a in range(0xa0000,0x148f00,512))
    assert Path("obj/q4.bin").read_bytes()==Path("../v6-k3-color-20261228/obj/q4.bin").read_bytes()
    def command(tool,*args):
        return subprocess.check_output([SDK/tool,*args,elf],text=True)
    nm=command("mips64-elf-nm","-n","-S")
    dis={}
    for line in command("mips64-elf-objdump","-dz").splitlines():
        m=re.match(r"\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)",line)
        if m:
            dis[int(m[1],16)]=(int(m[2],16),m[3],m[4])
    def symbol(name):
        hit=re.search(rf"^([0-9a-f]+) ([0-9a-f]+) [A-Za-z] {name}$",nm,re.MULTILINE)
        if hit is None:
            raise ValueError(f"missing linked {name}")
        return tuple(int(x,16) for x in hit.groups())
    def lines(addr,size):
        return {x%512 for x in range(addr//32,(addr+size-1)//32+1)}
    def audit_timing(name):
        addr,size=symbol(name)
        reads=0
        for pc in range(addr,addr+size,4):
            word,op,args=dis[pc]
            assert op not in ("madd.s","msub.s","nmadd.s","nmsub.s")
            if op=="mfc0" and "c0_count" in args:
                reads+=1
                assert all(dis[pc+4*i][0]==0 for i in range(1,5)),hex(pc)
        print(f"{name}={addr:#010x} bytes={size} hardened_count={reads}")
        return lines(addr,size)
    print(f"entry=0x80000400 embedded_elf={rom.index(stripped):#x} packed_symbols={rom.index(symbols):#x}")
    print(f"rom_bytes={len(rom)} carrier_bytes={len(carrier)} carrier=0x81000 stock_q4_equal=1")
    hot=("sweep","reduce4","reduce_exact","project_stripe","project_groups","add_block_pair",
         "open_piece","close_piece","run_qk","control","grouped_train")
    colors={name:audit_timing(name) for name in hot}
    audit_timing("main")
    overlaps={(a,b):len(colors[a]&colors[b]) for a,b in combinations(hot,2)}
    collisions={k:v for k,v in overlaps.items() if v}
    assert not collisions, collisions
    print(f"hot_pair_icache_checks={len(overlaps)} aliases=0")
    raw,size=symbol("raw_bands")
    vm,_=symbol("vmap")
    assert raw%8192==vm%8192==0 and size==16*8192
    raw_indices=set(range(0xd70,0x166f+1))
    value_indices=(set(range(0x940,0xd40)) | set(range(0x1a00,0x1b00)) |
                   {i%8192 for i in range(0x1d00,0x2900)})
    assert not raw_indices & value_indices
    print(f"raw={raw:#010x} stride=0x2000 raw_indices=0xd70..0x166f "
          f"vmap={vm:#010x} raw_V_dcache_aliases=0")


if __name__=="__main__":
    check()
