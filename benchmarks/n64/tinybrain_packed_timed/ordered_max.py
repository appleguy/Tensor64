"""TBMX. Only the standalone instrumented test image receives the hook."""
from pathlib import Path
from run import replace


def kernel(src):
    return replace(src, "        if (slab)\n            fold_strip", """        if (!slab) {
            extern void tbmx_after_launch(void);
            tbmx_after_launch();
        }
        if (slab)
            fold_strip""")


def data(src):
    # Identical native bands 2 and 5 give a cross-band tie. The second tape
    # amplifies only the last partial band. Keep all half scales finite.
    src = replace(src, "static unsigned band;", "static unsigned band,tape;")
    src = replace(src, "    band=i;", "    band=(!tape && i==5)?2:i;")
    return replace(src, "                uint8_t *block = native + (row * p.slabs + slab) * 210;",
                   """                word=(tape ? band==7 : band==2) ? 0x3800u : (word&0x83ffu)|0x0400u;
                uint8_t *block = native + (row * p.slabs + slab) * 210;""")


def producer():
    return """
int main(void)
{
    static uint8_t zeros[65536];
    for (tape=0;tape<2;++tape) {
        for (unsigned i=0;i<8;++i) {
            unsigned n=descriptor(i).rows*630, pad=(n+511u)/512u*512u-n;
            if (fwrite(produce(i),1,n,stdout)!=n || fwrite(zeros,1,pad,stdout)!=pad) return 1;
        }
        if (!tape && fwrite(zeros,1,19968,stdout)!=19968) return 1;
    }
    return fflush(stdout)!=0;
}
"""


def guest(src):
    for old, new in [
        ("TIMED_CASES=4", "TIMED_CASES=8"),
        ("0x10081000u+i*CAP", "0x10081000u+tape*0x80000u+i*65536u"),
        ("static bool piped(unsigned k) { return k==1 || k==2; }",
         Path(__file__).with_name("max.inc").read_text()),
        ('        debugf("TBCI,RUN,k=%u,selective=%u,drain=%u,end=%u\\n",k,(unsigned)piped(k),',
         '        tape=k/4;\n        debugf("TBMX,RUN,k=%u,deferred=%u,drain=%u,end=%u\\n",k,(unsigned)deferred(k),'),
        ("t->polls,t->raw,t->final);", "t->polls,t->raw,t->final);\n            report_scan(k,i);"),
        ("    selective=piped(k);", """    selective=true;
    trial_id=k;
    scanned=0;
    selected=UINT32_MAX;
    pending=N;
    high=0;"""),
        ("    post(0,t,start);", "    origin=start;\n    post(0,t,start);"),
        ("        t[i].enter=tbpt_count()-start;",
         """        if (deferred(k) && i) pending=i-1;
        t[i].enter=tbpt_count()-start;"""),
        ("        if (!early && i+1<N) post(i+1,&t[i+1],start);",
         "        if (!deferred(k) || i==N-1) select_band(i);"),
        ("    runs[k].end=tbpt_count()-start;", """    runs[k].end=tbpt_count()-start;
    if (!verified(k)) finish_guest(1);"""),
        ("    setup();\n    for (unsigned k=0;k<TIMED_CASES;++k) trial(k);",
         """    for (tape=0;tape<2;++tape) {
        selective=false;
        setup();
        for (unsigned k=4*tape;k<4*tape+4;++k) trial(k);
    }"""),
        ("Packed cache", "Packed max"),
        ("cases=8,runs=4", "cases=8,runs=8"),
    ]:
        src = replace(src, old, new)
    return src.replace("TBCI,", "TBMX,").replace("tbci28", "tbmx28")
