"""Stream pinned V6KC arithmetic into the isolated full-layer fixture."""
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_k3_stripe"
PIN = "564ca1be8137cbfff45ded8b2fff6630307f23b5"


def donor(name):
    for file in ("emit.py", "value.inc", "project.inc", "fixture.inc", "guest.inc", "host.inc"):
        pinned = subprocess.check_output(
            ["git","show",f"{PIN}:benchmarks/n64/v6_k3_stripe/{file}"],cwd=HERE)
        if (DONOR/file).read_bytes() != pinned:
            raise ValueError(f"V6KC donor drift: {file}")
    return subprocess.check_output([sys.executable,"-B","emit.py",name],cwd=DONOR,text=True)


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE/name).read_text() + "\n"


def section(src, first, last):
    start = src.index(first)
    return src[start:src.index(last,start)]


def emit(kind):
    src = donor(kind)
    if kind in ("guest","host"):
        first = src.index('#line 1 "fixture.inc"')
        fixture = section(src,"static void k_fixture(","static uint8_t projected_v_byte(")
        fixture = fixture.replace("bool next","unsigned band")
        fixture = fixture.replace("salt_case(2,next)","(0x125ae5u*band)^0x149d1bu")
        value = section(src,"static void set_value_fixture(","static unsigned v_oracle(")
        src = src[:first] + local("plan.h") + fixture + value + local("fixtures.inc")
        if kind == "host":
            return src + local("host.inc")
        src = src.replace("static _Alignas(16) slot slots[2][MAX_TILES];",
                          "static _Alignas(8192) struct {uint8_t pad[0xd60];"
                          "slot words[MAX_TILES];uint8_t tail[0x2000-0xd60-MAX_TILES*sizeof(slot)];"
                          "} raw_bands[16];\n"
                          "_Static_assert(sizeof raw_bands[0]==0x2000, \"uniform raw color\");")
        src = src.replace("static _Alignas(16) float results[2][MAX_ROWS];",
                          "static _Alignas(64) struct {uint8_t before[64];float words[64];"
                          "uint8_t after[64];} qk_out[16];")
        src = src.replace("if (j < p.rows*p.matrices)\n            result.logits += bits(actual[j]) != bits(expected[j]);\n"
                          "        else\n            result.guards += bits(actual[j]) != 0xa5a5a5a5u;",
                          "if (j < p.rows*p.matrices)\n"
                          "            result.logits += bits(actual[j]) != bits(expected[j]);")
        return (src + local("guest.inc") + "\n#endif\n").replace("V6KV,","V6QT,")
    if kind == "rules":
        src = src.replace("v6_k3_stripe","v6_qkv_train").replace("T64 V6 K3 Stripe","T64 V6 QKV Train")
        src = src.replace("include $(N64_INST)/include/n64.mk",
                          "include $(N64_INST)/include/n64.mk\n"
                          "N64_LDFLAGS := $(subst -Tn64.ld,-Tobj/train.ld,$(N64_LDFLAGS))")
        return src
    return src


if __name__ == "__main__":
    print(emit(sys.argv[1]),end="")
