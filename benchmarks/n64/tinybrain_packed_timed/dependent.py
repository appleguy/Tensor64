"""TBPD: build Q6 HALF ROM packets and a dependent PI -> SP reader."""
import subprocess
import sys

import run as timed

HERE, BASE = timed.HERE, timed.BASE
NAME = "tinybrain_packed_dependent"
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-dependent-r2-20261228"
END = "TBPD,END,cases=4,runs=4,bad=0,drain=1"
RATE = "--rate" in sys.argv
CONTROL = "--control" in sys.argv or RATE
PREPARE = "--prepare" in sys.argv
GATE = "--gate" in sys.argv or PREPARE
MAXIMUM = "--max" in sys.argv
CACHE = "--cache" in sys.argv or CONTROL or MAXIMUM
if CACHE:
    NAME = "tinybrain_packed_cache"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-cache-20261228"
    END = "TBCI,END,cases=8,runs=4,bad=0,drain=1"
if CONTROL:
    NAME = "tinybrain_packed_control"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-control-20261228"
    END = "TBCT,END,cases=8,runs=8,bad=0,drain=1"
LENGTH = 504000 if CACHE else 241920
if RATE:
    NAME = "tinybrain_packed_rate"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-rate-20261228"
    END = "TBR4,END,cases=8,runs=8,bad=0,drain=1"
    LENGTH = 7*65536+89*512
if MAXIMUM:
    import ordered_max
    if CONTROL:
        raise ValueError("choose one fixture")
    NAME = "tinybrain_packed_max"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-max-20261228"
    END = "TBMX,END,cases=8,runs=8,bad=0,drain=1"
    LENGTH = 15*65536+89*512
if GATE:
    if CACHE:
        raise ValueError("choose one fixture")
    NAME = "tinybrain_packed_gate"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-gate-20261228"
    END = "TBGE,END,cases=4,runs=8,bad=0,drain=1"
    LENGTH = 2*131072+56*512
if PREPARE:
    NAME = "tinybrain_packed_prepare"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-prepare-20261228"
    END = "TBAP,END,cases=2,runs=4,bad=0,drain=1"


def fixture(base, host):
    src = base.source(BASE/"check.c")
    if GATE:
        return gate_fixture(src, host)
    # Offset only synthetic weight generation, in both native and oracle.
    src = timed.replace(src, "static unsigned code(shape", "static unsigned band;\nstatic unsigned code(shape")
    src = timed.replace(src, "    unsigned limit = p.q6 ? 63 : 15;",
                        "    r += 104*band;\n    unsigned limit = p.q6 ? 63 : 15;")
    src = src[:src.index("void tb_pk_audit_tile(")] + """
static shape descriptor(unsigned i)
{
    return (shape){"head", i==3 ? 72 : 104, 3, 1, true};
}
static const uint8_t *produce(unsigned i)
{
    shape p=descriptor(i);
    band=i;
    make_fixture(p);
    repack(p);
    return trailers(p,TB_PK_Q6_HALF);
}
"""
    if CACHE:
        src = timed.replace(src, "row + 5 * slab", "row + 5 * slab + band")
        src = timed.replace(src, "i==3 ? 72", "i==7 ? 72")
    if MAXIMUM:
        src = ordered_max.data(src)
        if host:
            return src+ordered_max.producer()
    if host:
        producer = """
int main(void)
{
    for (unsigned i=0;i<4;++i) {
        unsigned n=descriptor(i).rows*630;
        if (fwrite(produce(i),1,n,stdout)!=n) return 1;
    }
    return fflush(stdout)!=0;
}
"""
        if RATE:
            producer = timed.replace(producer, "        if (fwrite(produce(i),1,n,stdout)!=n) return 1;",
                                     """        static const uint8_t pad[512]={0};
        const unsigned extra=(512-n%512)%512;
        if (fwrite(produce(i),1,n,stdout)!=n || fwrite(pad,1,extra,stdout)!=extra) return 1;""")
        return src + (producer.replace("i<4;", "i<8;") if CACHE else producer)
    checks = base.source(BASE/"check.c")
    begin = checks.index("        for (unsigned row = 0; row < p.rows; ++row)", checks.index("static unsigned run_case("))
    fold = checks[begin:checks.index("\n    }\n    for (unsigned j", begin)]
    timing = (HERE/"timed.inc").read_text()
    count = timing[timing.index("static inline unsigned tbpt_count"):timing.index("static void finish_guest")]
    finish = timing[timing.index("static void finish_guest"):timing.index("    for (unsigned i=0;i<used;")]
    finish += "    emit();\n"+timing[timing.index("    if (bad)\n"):timing.index("static bool timed_prepare")]
    finish = (finish.replace("    unsigned final=timing_tuple();", "    restore_pi();\n    unsigned final=timing_tuple();")
              .replace("TBPT,", "TBPD,").replace("tbpt28", "tbpd28")
              .replace("cases=18,runs=5", "cases=4,runs=4"))
    guest = "#define TB_PK_N64_CHECK\n"+src+count+(HERE/"dependent.inc").read_text().replace(
        "/* FOLD */", fold).replace("/* FINISH */",finish)
    if not CACHE:
        return guest
    for old, new in [
        ("N=4, CAP=", "N=8, CAP="),
        ("    data_cache_hit_writeback_invalidate(data,bytes(i));", "    maintain(data,i);"),
        ("static void post(", (HERE/"cache.inc").read_text()+"\nstatic void post("),
        ("const bool early=piped(k);", "const bool early=true;\n    selective=piped(k);"),
        ("const uint8_t *packet=produce(i+2);", """data_cache_hit_invalidate(slots[i].data,CAP);
        const uint8_t *packet=produce(i+6);"""),
        ("packet,bytes(i+2)", "packet,bytes(i+6)"),
        ("data+bytes(3),produce(1)+bytes(3),CAP-bytes(3)", "data+bytes(7),produce(5)+bytes(7),CAP-bytes(7)"),
        ("start of band 1", "start of band 5"),
        ("tinybrain_packed_dependent", NAME), ("Packed dependent", "Packed cache"),
        ("pipe=%u", "selective=%u"), ("cases=4,runs=4", "cases=8,runs=4"),
    ]:
        guest = timed.replace(guest, old, new)
    guest = guest.replace("TBPD,", "TBCI,").replace("tbpd28", "tbci28")
    if MAXIMUM:
        return ordered_max.guest(guest)
    if CONTROL:
        from control import instrument
        return instrument(guest, rate=RATE)
    return guest


def gate_fixture(src, host):
    common = src[:src.index("void tb_pk_audit_tile(")]
    body = (HERE/"gate.inc").read_text()
    if host:
        return common+body
    dep = (HERE/"dependent.inc").read_text()
    timing = (HERE/"timed.inc").read_text()

    def part(code, start, end):
        i = code.index(start)
        return code[i:code.index(end, i)]

    finish = part(timing, "static void finish_guest", "    for (unsigned i=0;i<used;")
    finish += "    emit();\n"+part(timing, "    if (bad)\n", "static bool timed_prepare")
    finish = finish.replace("    unsigned final=timing_tuple();", "    restore_pi();\n    unsigned final=timing_tuple();")
    finish = finish.replace("TBPT,", "TBGE,").replace("tbpt28", "tbge28").replace("cases=18,runs=5", "cases=4,runs=8")
    for token, fragment in {
        "CLOCKS":part(timing, "static inline unsigned tbpt_count", "static void finish_guest"),
        "TYPES":part(dep, "typedef struct {", "static struct {"),
        "RESTORE":part(dep, "static void restore_pi(", "static void emit("),
        "OBSERVE":part(dep, "static void observe(", "static void post("),
        "JOIN":part(dep, "static void join(", "static void setup("),
        "FINISH":finish,
    }.items():
        body = timed.replace(body, "/* "+token+" */", fragment)
    if PREPARE:
        body = ("#define TB_EARLY_PREPARE\n" + body.replace("TBGE,", "TBAP,")
                .replace("tbge28", "tbap28").replace("tinybrain_packed_gate", NAME)
                .replace("Packed gate", "Packed prepare").replace("cases=4,runs=8", "cases=2,runs=4"))
    return "#define TB_PK_N64_CHECK\n"+common+body


def build(base, *, swiglu=False, compute_only=False, router=False):
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
    base.mac(BUILD, "test", "!", "-e", NAME+".z64")
    if not compute_only:
        base.mac(BUILD, 'export TMPDIR="$PWD/obj"; clang -std=c11 -O2 -x c - -o obj/producer && '
                 f'./obj/producer >obj/packets.bin && test "$(wc -c <obj/packets.bin)" -eq {LENGTH} && '
                 'zhash obj/packets.bin', data=fixture(base, True))
    rules = ((BASE/"Makefile").read_text().replace(BASE.name, NAME)
             .replace("T64 Packed Kernels", "T64 Packed Dependent"))
    rules = timed.replace(rules, NAME+".z64: obj/"+NAME+".elf\n", NAME+".z64: obj/"+NAME+""".elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 524288 obj/packets.bin
	dd if=$@ bs=32 skip=16512 count=PACKET_BLOCKS 2>/dev/null | cmp obj/packets.bin -
""")
    if compute_only:
        rules = rules.replace(" --align 524288 obj/packets.bin","")
        rules = rules.replace("\tdd if=$@ bs=32 skip=16512 count=PACKET_BLOCKS 2>/dev/null | cmp obj/packets.bin -\n","")
    rules = rules.replace("PACKET_BLOCKS", str(LENGTH//32))
    if GATE:
        rules = rules.replace("T64 Packed Dependent", "T64 Packed Prepare" if PREPARE else "T64 Packed Gate")
    if MAXIMUM:
        rules = rules.replace("T64 Packed Dependent", "T64 Packed Max")
    if RATE:
        rules = rules.replace("T64 Packed Dependent", "T64 Packed Rate")
    if CACHE:
        rules = rules.replace("T64 Packed Dependent", "T64 Packed Control" if CONTROL else "T64 Packed Cache")

    if swiglu:
        rules += timed.swiglu_rules(base)
    if router:
        rules += timed.swiglu_rules(base).replace("swiglu","router")

    def make(target, data=""):
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
                 'make -B -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
                 "dependent", rules, base.SDK, target, data=data)

    kernels = base.source(BASE/"packed_kernels.c")
    embed = (BASE/"embed.S").read_text()
    if swiglu:
        make("swiglu", (BASE/"swiglu.S").read_text())
        embed += '\n#define TB_PK_SW_BIN "obj/swiglu.bin"\n' + (BASE/"swiglu_embed.S").read_text()
        kernels = base.source(BASE/"swiglu.c")
    if router:
        make("router", (BASE/"router.S").read_text())
        embed += '\n#define TB_PK_RT_BIN "obj/router.bin"\n' + (BASE/"router_embed.S").read_text()
        kernels = "#define TB_PK_RT_CLOCK\n"+base.source(BASE/"router.c")
    make("kernels", ordered_max.kernel(kernels) if MAXIMUM else kernels)
    make("check", fixture(base, False))
    make("embed", embed)
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/"+name],
            cwd=BASE.parent/"sol5_submit_v1", text=True))
    make(NAME+".z64")
    make("audit")
    base.mac(BUILD, f"chmod a-w {NAME}.z64 obj/{NAME}.elf && wc -c {NAME}.z64 && zhash obj/{NAME}.elf")


def ares(base):
    script = (base.donor("v6_k3_stripe/ares.sh")
              .replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", BUILD)
              .replace("v6_k3_stripe", NAME)
              .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1", END)
              .replace("V6KV,", END[:5]))
    subprocess.run(["bash", "-ec", script], check=True)


if __name__ == "__main__":
    {"build":build, "ares":ares, "guest":lambda b:print(fixture(b, False))}[sys.argv[1]](timed.donor())
