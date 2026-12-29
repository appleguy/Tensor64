"""Build the 29-band expert chain using the TBR4 PI and recovery paths."""
import sys

import dependent as dep
from run import HERE, BASE, donor, replace

HALF = "--half" in sys.argv
TAG = "TBES" if HALF else "TBEX"
dep.NAME = "tinybrain_packed_expert" + ("_half" if HALF else "")
dep.BUILD = "/Volumes/NVM/T64-build/"+dep.NAME.replace("_","-")+"-r2-20261228"
dep.END = TAG+",END,cases=29,runs=8,bad=0,drain=1"
dep.CACHE = dep.CONTROL = dep.RATE = True
dep.LENGTH = 17*28672 + 12*(27136 if HALF else 18944)
rate_fixture = dep.fixture


def fixture(base, host):
    rate = rate_fixture(base, False)

    def fragment(start, stop):
        i = rate.index(start)
        return rate[i:rate.index(stop, i)]

    src = rate[:rate.index("static shape descriptor(")]
    # Restrict the synthetic outer factors to keep SwiGLU inputs nonsaturating.
    # Keep the original half trailers in the Q6 case as in the publisher.
    src = replace(src, "0x2400 |", "0x0800 |")
    src = replace(src, "0x2000 |", "0x0400 |")
    src = replace(src, "r += 104*band;", "r += 64*band;")
    src = replace(src, fragment("                unsigned idx = (row", "                write_be(packed.q6"),
                  "                uint16_t word=read16(native+(row*p.slabs+slab)*210+208);\n")
    src = replace(src, fragment("        /* Synthetic rows put", "        for (unsigned r = 0; r < p.rows*p.matrices;"),
                  """        float peak=0;
        for (unsigned j=0;j<K;++j)
            if (fabsf(inputs[s][j])>fabsf(peak)) peak=inputs[s][j];
        const float inv=peak==0 ? 0 : -127.f/peak;
""")
    src = replace(src, "const float da = 1.0f / inv,", "const float da = inv==0 ? 0 : 1.0f / inv,")
    src = src.replace("#define TB_PK_N64_CHECK\n", "") if host else src
    code = (HERE/"expert.inc").read_text()
    src += "\n#define DOWN_HALF "+str(int(HALF))+"\n"
    if host:
        return src + code.split("/* GUEST */")[0] + "\n#endif\n"
    native = base.donor("tinybrain/tinybrain.c")
    start = native.index("        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i];")
    swiglu = native[start:native.index("        jobs[j] = (struct matvec)",start)]
    shared = fragment("static inline unsigned tbpt_count", "static unsigned bytes(unsigned i)")
    shared = replace(shared, "N=8, CAP=65520", "N=29, CAP=28416")
    shared = replace(shared, "float out[104]", "float out[64]")
    shared = replace(shared, "static float oracle_rows[N][104];", "")
    shared += fragment("#define T64_PI_PWD 4", "static void emit(")
    shared += "static void emit(void);\n"
    shared += fragment("static void finish_guest(unsigned bad) __attribute__", "/* The first two DMAs")
    shared += fragment("static void post(", "static void setup(")
    shared = replace(shared, "maintain(data,i);", "data_cache_hit_writeback_invalidate(data,bytes(i));")
    shared = replace(shared, "cases=8,runs=8", "cases=29,runs=8")
    main = rate[rate.rindex("int main(void)"):]
    report = fragment("static void emit(void)\n{", "static void finish_guest(unsigned bad) __attribute__")
    report = replace(report, "        report_window(k);", """        report_window(k);
        phase *a=&phases[k];
        debugf("TBR4,CPU,k=%u,begin=%u,ready=%u,act=%u,done=%u,down=%u,witness=0x%08x\\n",
               k,a->begin,a->ready,a->act,a->done,a->down,a->witness);""")
    for key,value in (("TIMERS",shared),("REPORT",report),("SWIGLU",swiglu),("MAIN",main)):
        code = replace(code, "/* "+key+" */", value)
    return (src+code.replace("TBR4,",TAG+",").replace("tbr428",TAG.lower()+"28")
            .replace("Packed rate","Expert half" if HALF else "Expert Q4"))


if __name__ == "__main__":
    dep.fixture = fixture
    {"build":dep.build, "ares":dep.ares, "guest":lambda b: print(fixture(b,False))}[sys.argv[1]](donor())
