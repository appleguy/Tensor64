"""Build one isolated full/reduced lease contrast from the pinned V6QTS donor."""
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_qkv_train_scheduled"
PIN = "a603ed53622b11f71d16a92b99eee7ad5afba5f3"
TRAIN_PIN = "323ab8a520ee6c782d3a09f26301779266ecabd8"
STRIPE_PIN = "564ca1be8137cbfff45ded8b2fff6630307f23b5"
NAME = "v6_qkv_owned"
MAC_PIN = "v6-qkv-owned-20261228"
ARMS = "frrfrffrfr"


def pinned(name, folder=DONOR, revision=PIN):
    content = subprocess.check_output(
        ["git", "show", f"{revision}:benchmarks/n64/{folder.name}/{name}"], cwd=HERE)
    if (folder / name).read_bytes() != content:
        raise ValueError(f"donor drift: {folder.name}/{name}")
    return content.decode()


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"expected one {old!r}")
    return src.replace(old, new, 1)


def section(src, start, stop):
    lo = src.index(start)
    hi = src.index(stop,lo)
    return src[lo:hi]


def local(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text() + "\n"


def compose(kind):
    pinned("emit.py")
    src = runpy.run_path(str(DONOR / "emit.py"))["compose"](kind)
    if kind=="rules":
        return src.replace(DONOR.name, NAME).replace("T64 V6 QKV Scheduled", "T64 V6 QKV Owned")
    if kind=="host":
        return src.replace("V6QTS,", "V6QO,")
    if kind!="guest":
        return src
    src = once(src, "CASES=20", "CASES=10")
    src = src[:src.index('static void start_case(')] + section(
        src, '    if (r->diagnostic) {\n        for (unsigned i=0;i<r->n;', '    const bool ok=restored')
    src = once(src, '    if (r->diagnostic) {\n        for (unsigned i=0;i<r->n;',
               'static void emit_owned_diagnostics(unsigned id,const run_state *r)\n{\n'
               '    if (r->diagnostic) {\n        for (unsigned i=0;i<r->n;') + "}\n"
    arm_lines = section(src, "static const char arms[]", "typedef struct { unsigned band,src")
    src = once(src, arm_lines, "")
    src = once(src, " && sizeof arms-1 == CASES", "")
    src = once(src, "static _Alignas(8192) struct {\n    uint8_t low[0x940];",
               "typedef struct {\n    uint8_t low[0x940];")
    src = once(src, "} vmap;", "} value_map;\n#define vmap (*(value_map *)(uintptr_t)0x805ee000u)")
    raw = section(src, "static _Alignas(8192) struct {uint8_t pad[0xd60]", "static slot *returned")
    src = once(src, raw, "")
    qk = section(src, "static _Alignas(64) struct {uint8_t before[64];float words[64];", "} qk_out[16];")
    src = once(src, qk + "} qk_out[16];\n", "")
    src = once(src, '    bool grouped,diagnostic;', '    bool grouped,diagnostic,full;\n    unsigned weight_lines;')
    start = src.index("static _Alignas(64) struct {uint8_t before[64]; float values[64];")
    finish = src.index("static uint32_t act_before;",start)
    src = src[:start] + local("lease.h") + src[finish:]
    readers = section(src,"static void (*stripe_reader)","static uint8_t *cached")
    src = once(src, readers, "")
    claim = section(src, "static bool claim(void)", "static unsigned complete(")
    src = once(src, claim, "static void weight_invalidate(unsigned band,unsigned slot,bool full);\n\n")
    old = section(src, "        if (is_v(p->band)) {", "    if (r->owner[slot]!=")
    src = once(src, old, """        if (timed && r->full) {
            weight_invalidate(p->band,slot,true);
            r->weight_lines+=is_v(p->band) ? V_LINES : Q_LINES;
        }
    }
""")
    src = once(src, "    returned=raw_bands[b].words;\n    actual=qk_out[b].words;",
               "    returned=(__typeof__(returned))cached(RAW);\n    actual=(float *)cached(QK_OUT)+b*ROWS;")
    src = once(src, "        r->qwork[b].lo=count();\n    sweep",
               "        r->qwork[b].lo=count();\n    memset(actual,0,ROWS*sizeof(float));\n    sweep")
    src = once(src, "memcpy(value_out[b-V0].values,vmap.out,sizeof vmap.out);",
               "memcpy((float *)cached(V_OUT)+(b-V0)*ROWS,vmap.out,sizeof vmap.out);")
    ctrl = section(src, "static __attribute__((noinline,noclone)) void control(",
                   "static __attribute__((noinline,noclone)) void grouped_train(")
    src = once(src, ctrl, "")
    src = once(src, "            group_reader(", "            project_groups_scheduled(")
    return (src + local("owned.inc") + "\n#endif\n").replace("V6QTS,", "V6QO,")


if __name__=="__main__":
    print(compose(sys.argv[1]),end="")
