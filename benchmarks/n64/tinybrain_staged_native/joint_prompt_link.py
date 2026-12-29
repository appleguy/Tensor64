"""Verify the linked b10 pair differs only in selector words and receipt strings."""

from pathlib import Path
from struct import unpack_from
import sys


def read_image(folder):
    path = Path(folder)/"build"/"tinybrain_joint_b10"
    elf = path.with_suffix(".elf").read_bytes()
    assert elf[:6]==b"\x7fELF\x01\x02"
    header = unpack_from(">16sHHIIIIIHHHHHH", elf)
    sections = [unpack_from(">IIIIIIIIII", elf, header[6]+i*header[11])
                for i in range(header[12])]
    strings, length = sections[header[13]][4:6]
    names = elf[strings:strings+length]
    linked = {}
    for name, kind, flags, addr, offset, size, *_ in sections:
        if flags&2:
            linked[names[name:].split(b"\0",1)[0].decode()] = (
                addr, size, None if kind==8 else elf[offset:offset+size])
    symbols = {}
    for line in path.with_suffix(".nm").read_text().splitlines():
        fields = line.split()
        if len(fields) in (3,4):
            symbols[fields[-1]] = (int(fields[0],16), int(fields[1],16) if len(fields)==4 else 0)
    return linked, symbols


def main(fixed, early):
    before, syms = read_image(fixed)
    after, esyms = read_image(early)
    assert syms==esyms and before.keys()==after.keys()
    selector, size = syms["jp_order"]
    assert size==24
    expected_early=(3,0,0,3,0,0,3,0,0,3,3,3)
    for name, (addr, size, data) in before.items():
        expected = data
        if name==".data":
            assert addr<=selector and selector+24<=addr+size
            index = selector-addr
            assert unpack_from(">12H", data, index)==(0,)*12
            expected = data[:index]+bytes(v for rank in expected_early for v in (0,rank))+data[index+24:]
        if name==".rodata":
            expected = data.replace(b"TBJK", b"TBJZ").replace(b"tbjk29", b"tbjz29")
        assert after[name]==(addr,size,expected), name
        print(name, f"{addr:08x}", size)
    for key in ("jp_order","prompt","mr_base","mr_size","mr_start","jg_gate","jg_down_q4",
                "jg_down_half","jg_head_two","jf_gate","jf_down_q4","jf_down_half",
                "pk_timeout_ticks","__bss_end"):
        addr, size = syms[key]
        print(key, f"{addr:08x}", size)
    spans = []
    for key in ("buffer","hp_second","scratch"):
        addr, size = syms[key]
        assert addr%64==0 and (key=="scratch" or size>=65536)
        if key=="buffer":
            print(key+" landing", f"[{addr:08x},{addr+65536:08x})")
        spans.append((addr,addr+size))
        print(key, f"[{addr:08x},{addr+size:08x})")
    assert all(end<=other or other_end<=start for i,(start,end) in enumerate(spans)
               for other,other_end in spans[:i])


if __name__ == "__main__":
    main(*sys.argv[1:])

# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
