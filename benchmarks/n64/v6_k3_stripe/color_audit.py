"""Compare both pins, including the loadable bytes actually packaged by n64tool."""
from pathlib import Path
import re
import struct
import subprocess


OLD = Path("../v6-k3-stripe-20261228")
NEW = Path(".")
CALLS = (0x80013a7c, 0x80013afc, 0x80013f28, 0x80013fec)
ERRORS = {0x80011e90:b"sp_timeout", 0x80011fd8:b"pi_timeout",
          0x80011fe4:b"pi_error", 0x80014018:b"case_pi"}
SWEEP = (0x80013000, 0x800165c0)
PROGRAMS = {"sweep":4, "measure":21, "project_stripe":0, "finish_pi":4,
            "reduce4":0, "reduce.isra.0":0, "data_cache_hit_invalidate":0,
            "wait_slow":None}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def loads(elf):
    require(elf[:6] == b"\x7fELF\x01\x02", "ELF32 MSB required")
    entry, base = struct.unpack_from(">II", elf, 24)
    stride, count = struct.unpack_from(">HH", elf, 42)
    result = {}
    for i in range(count):
        kind, off, va, pa, size, mem = struct.unpack_from(">IIIIII", elf, base+stride*i)
        if kind == 1:
            require(va == pa and size <= mem and off+size <= len(elf), "invalid LOAD")
            result[va] = mem, elf[off:off+size]
    require(entry == 0x80000400 and sorted(result) == [0x80000000, entry], "bad load addresses")
    return result


class Guest:
    def __init__(self, root, stem):
        name = "v6_k3_" + stem
        self.rom = (root/(name+".z64")).read_bytes()
        self.carrier = (root/"obj/carrier.bin").read_bytes()
        self.rsp = (root/"obj/q4.bin").read_bytes()
        elf = (root/"obj"/(name+".elf")).read_bytes()
        payload = (root/"obj"/(name+".elf.stripped")).read_bytes()
        syms = (root/"obj"/(name+".elf.sym")).read_bytes()
        elf_at = self.rom.find(payload)
        sym_at = self.rom.find(syms)
        require(elf_at >= 0 and sym_at >= elf_at+len(payload) and sym_at+len(syms) <= 0x81000,
                "missing packaged ELF or symbols")
        require(self.rom.find(self.carrier) == 0x81000 and len(self.rom) == 966656
                and len(self.carrier) == 423936 and len(self.rsp) == 512, "carrier or RSP")
        self.segments = loads(elf)
        require(self.segments == loads(self.rom[elf_at:]), "ROM and ELF disagree")
        self.code = self.segments[0x80000400][1]
        self.sym = {}
        for row in (root/"cpu.nm").read_text().splitlines():
            match = re.fullmatch(r"([a-f0-9]+) ([a-f0-9]+) ([a-zA-Z]) (\S+)", row)
            if match:
                self.sym[match[4]] = int(match[1],16), int(match[2],16), match[3]
        print(f"{name} packaged_elf={elf_at:#x} symbols={sym_at:#x} carrier=0x81000 LOADs_match=1")

    def words(self, name):
        va, size, _ = self.sym[name]
        return struct.unpack_from(f">{size//4}I", self.code, va-0x80000400)

    def lines(self, name):
        va, size, _ = self.sym[name]
        return {(pc >> 5) & 511 for pc in range(va,va+size,4)}


def audit():
    a, b = Guest(OLD, "stripe"), Guest(NEW, "color")
    require(NEW.joinpath("v6_k3_color.z64").stat().st_mode & 0o222 == 0, "unsealed pin")
    require(a.rsp == b.rsp and a.carrier == b.carrier, "different raw inputs or RSP program")
    require(a.segments[0x80000000] == b.segments[0x80000000]
            and a.segments[0x80000400][0] == b.segments[0x80000400][0], "changed memory footprint")
    require((a.sym["sweep"][0],b.sym["sweep"][0]) == SWEEP, "unexpected relocation")
    print("Q4=512 and carrier=423936 byte-identical, exception vectors and RAM footprint unchanged")

    # Verify the static MIPS instruction stream, including all stack traffic.
    for name, expected in PROGRAMS.items():
        left, right = a.words(name), b.words(name)
        pc, size, _ = a.sym[name]
        target = b.sym[name][0]
        require(name == "sweep" or pc == target, "other hot routine moved")
        changes = tuple(pc+4*i for i,(x,y) in enumerate(zip(left,right,strict=True)) if x != y)
        expected_changes = tuple(sorted(x for x in (*CALLS, *ERRORS) if pc <= x < pc+size))
        require(changes == expected_changes, "changed instructions in "+name)
        for loc in changes:
            i = (loc-pc)//4
            for guest, start, words in zip((a,b), SWEEP, (left, right)):
                if loc in CALLS:
                    require(words[i] == 0x0c000000 | ((start >> 2) & 0x03ffffff), "wrong JAL")
                else:
                    # The new guest's status string moved the diagnostic pool.
                    # Only the immediate in a fail() JAL delay slot may differ.
                    fail = 0x0c000000 | ((guest.sym["fail"][0] >> 2) & 0x03ffffff)
                    pointer = 0x80020000 + (words[i] & 0xffff)
                    require(words[i-1] == fail and words[i] >> 16 == 0x2484
                            and guest.code.startswith(ERRORS[loc]+b"\0",pointer-0x80000400),
                            "changed failure path")
        stamps = [i for i,w in enumerate(right) if w & 0xffe0ffff == 0x40004800]
        if expected is not None:
            require(len(stamps) == expected and all(right[i+1:i+5] == (0,)*4 for i in stamps),
                    "changed Count guards in "+name)
        # GPR/FPU load and store families with sp as base. Equality above
        # checks both the accessed offset and register, including spills.
        sp = sum(w >> 26 >= 32 and ((w >> 21) & 31) == 29 for w in left)
        print(f"{name} {pc:#010x}->{target:#010x} bytes={size} changed={len(changes)} "
              f"stack_ops={sp} count_reads={len(stamps)}")
    print("JAL retargets", *(f"{v:#010x}" for v in CALLS))
    print("off-path fail() argument immediates", *(f"{k:#010x}={v.decode()}" for k,v in ERRORS.items()))
    data = {k:v for k,v in a.sym.items() if v[2].lower() in ("b","d","s","g")}
    require(data == {k:v for k,v in b.sym.items() if v[2].lower() in ("b","d","s","g")},
            "data symbols shifted")
    print("matched_data_symbols",len(data))
    print(" ".join(f"{k}={data[k][0]:#010x}" for k in
                   ("actual","live_q4","returned","vmap","results","alpha","slots","acts4","packed")))
    moved = {k for k,v in a.sym.items() if v != b.sym.get(k)}
    require(set(a.sym) == set(b.sym), "changed symbol set")
    for k in sorted(moved):
        print(f"moved {k} {a.sym[k][0]:#010x}->{b.sym[k][0]:#010x}")
    for name in PROGRAMS:
        if name == "sweep":
            continue
        old = len(a.lines("sweep") & a.lines(name))
        new = len(b.lines("sweep") & b.lines(name))
        require(not new and (name != "reduce4" or old == 25), "bad I-cache placement")
        print(f"all_sweep_indices_intersect_{name}={old}->{new}")
    subprocess.run(["zhash", str(OLD/"v6_k3_stripe.z64"), "v6_k3_color.z64", "obj/q4.bin"], check=True)


if __name__ == "__main__":
    audit()

# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.202
