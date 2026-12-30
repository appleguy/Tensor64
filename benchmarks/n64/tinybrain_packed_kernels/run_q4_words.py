"""Offline qi vs Q4W, reusing TBQI inputs, oracle, linker and trace harness.

With the repo root on PYTHONPATH run python3 -B run_q4_words.py audit.
For a fresh comparison set TB_QW_BUILD to a new Mac build directory,
then use host, build, ares, audit in that order. Arm 0 is qi (q4_strip.bin),
arm 1 is Q4W (q4i.bin). Inherited filenames do not identify the programs.
"""
import os
import sys
from unittest.mock import patch

import q4_issue_run as qi
import q4_words as qw

BUILD = os.environ.get("TB_QW_BUILD","/Volumes/NVM/T64-build/tinybrain-q4-words-pn-20261230")
edit = qi.edit
LOG = r"""
#ifdef TB_PK_N64_CHECK
extern unsigned qw_trace;
extern unsigned qw_time[9][4];
static unsigned qw_diagnostic(unsigned test)
{
    const uint8_t *p=qs_prepare(3,test);
    if (!p) return 1;
    for (qi_arm=0;qi_arm<2;++qi_arm) {
        qs_reset();
        tb_pk_q4s_poison();
        if (sp.failed || sp.loaded) return 1;
        data_cache_hit_writeback_invalidate(packed.q4,QI_BYTES);
        qs_skip_audit=true;
        qw_trace=1;
        unsigned lo=qs_stamp();
        bool ok=tb_pk_project_q4_strip(&sp,&prepared,p,QI_BYTES,64,result.output);
        unsigned joined=qs_stamp();
        ok=tb_pk_drain(&sp) && ok;
        unsigned hi=qs_stamp();
        qw_trace=0;
        qs_skip_audit=false;
        if (!ok || sp.failed || sp.loaded || !tb_pk_q4s_guards(768)) return 1;
        for (unsigned i=0;i<64;++i)
            if (bits(result.output[i])!=bits(expected[i])) return 1;
        QS_LOG("QW,D,%u,%u,%u,%u,%u\n",test,qi_arm,lo,joined,hi);
        for (unsigned i=0;i<9;++i) {
            unsigned *r=qw_time[i];
            QS_LOG("QW,F,%u,%u,%u,%u,%u\n",i,r[0],r[1],r[2],r[3]);
        }
    }
    return 0;
}
#endif
"""
HALVES = r"""
#ifdef TB_PK_HOST_TEST
static unsigned qw_exhaustive(void)
{
    _Alignas(16) uint8_t m[32];
    _Alignas(16) int32_t w[16];
    _Alignas(16) uint16_t raw[32];
    struct tb_pk_input in={.alpha={-0x1.1p-7f}};
    for (unsigned l=0;l<16;++l) {
        w[l]=(l&1?-1:1)*(l<8?30723839:2048255);
        write_be(m+2*l,(uint16_t)(0xb000+l));
    }
    memcpy(raw,w,sizeof w);
    for (unsigned h=0;h<65536;++h) {
        unsigned lane=h%16;
        write_be(m+2*lane,h);
        uint64_t ok=UINT64_C(0x8000800080008000);
        for (int i=0;i<4;i++) ok&=q4w_normals(m+8*i);
        int normal=(h&0x7c00u)!=0 && (h&0x7c00u)!=0x7c00u;
        if ((ok==UINT64_C(0x8000800080008000))!=normal) return 1;
        if (normal && bits(q4w_normal(h))!=bits(half_reference(h))) return 1;
        if ((h&0x7c00u)!=0x7c00u) {
            float y[8]={0};
            q4w_reduce(&in,0,m,raw,y);
            for (unsigned i=0;i<8;++i) {
                float p=half_reference(read_be(m+2*i))*(float)w[i];
                float n=half_reference(read_be(m+16+2*i))*(float)w[i+8];
                float z=0;
                z+=in.alpha[0]*(p-n);
                if (bits(y[i])!=bits(z)) return 1;
            }
        }
        write_be(m+2*lane,(uint16_t)(0xb000+lane));
    }
    QS_LOG("QW,H,encodings=65536,finite=63488,bad=0\n");
    return 0;
}
#endif
"""


def checks():
    s=qi.checks()
    point="static unsigned qi_checks(void)"
    s=edit(s,point,LOG+HALVES+"\n"+point)
    s=edit(s,"    if (!test) bad+=qs_bad_calls(p,slabs*8*1184);",
           "    if (!test) for (qi_arm=0;qi_arm<2;++qi_arm) bad+=qs_bad_calls(p,slabs*8*1184);")
    return edit(s,"        bad+=qi_epoch(i,order[i]);",
                """        bad+=qi_epoch(i,order[i]);
    if (!bad) bad+=qw_diagnostic(0);
    if (!bad) bad+=qw_diagnostic(1);
#else
    if (!bad) bad+=qw_exhaustive();""")


def pair(source):
    # The timing fixture uses an explicit empty tag between arms. This
    # experimental selector and the diagnostics never enter consumer().
    s="extern unsigned qi_arm;\n"+qw.consumer(source)
    s=edit(s,"        q4w_model(words);","        if (qi_arm) q4w_model(words);")
    s=edit(s,"        q4w_audit(words);", """#ifndef TB_PK_HOST_TEST
        if (!qw_trace)
#endif
        {
            if (qi_arm) q4w_audit(words);
            else tb_pk_audit_tile(words,true);
        }""")
    tail="(input,slab,source+1152,words,out+(i%Q4S_TILES)*TB_PK_LANES);"
    s=edit(s,"        q4w_reduce"+tail,
           "        if (qi_arm) q4w_reduce"+tail+"\n        else reduce"+tail)
    point="static void q4s_fold("
    s=edit(s,point,"""#if defined(TB_PK_AUDIT) && !defined(TB_PK_HOST_TEST)
unsigned qw_trace,qw_time[9][4];
#define QW_TIME(slot) do { if (qw_trace) qw_time[group][slot]=pk_count(); } while(0)
#else
#define QW_TIME(slot) ((void)0)
#endif
"""+point)
    s=edit(s,"        if (!last) {","        QW_TIME(0);\n        if (!last) {")
    s=edit(s,"        MEMORY_BARRIER();\n#endif\n        if (!delayed",
           "        QW_TIME(1);\n        MEMORY_BARRIER();\n#endif\n        if (!delayed")
    return edit(s,"            q4s_fold(input,packet,out,done,end);",
                "            QW_TIME(2);\n            q4s_fold(input,packet,out,done,end);\n            QW_TIME(3);")


def audit_program():
    """Extend the TBQI in-place ELF/ROM, Count and per-DMA address audit."""
    s=(qw.HERE/"q4_issue_audit.py").read_text()
    s=edit(s,"assert n==832","assert n in (832,1376)")
    s=edit(s,"len(runs)==60","len(runs)==64")
    s=edit(s,'"lean_drain","transfer.constprop.0"',
           '"lean_drain","transfer.constprop.0","q4s_run","tb_pk_drain"')
    s=edit(s,"assert len(sites)==4","assert len(sites)==6")
    s=edit(s,"        c=z[\"commands\"]", """        c=z["commands"]
        assert c[0][:4]==(4096,z["code"],(832,1376)[r["arm"]],0)""")
    s=edit(s,"return runs[52:]","return runs[52:60]")
    # Replace the stock -> qi permutation proof with both sealed image checks.
    s=s[:s.index("    assert digest(control_elf)")] + """
    a,b=[Path("obj/"+key+".bin").read_bytes() for key in ("q4_strip","q4i")]
    assert len(a)==832 and len(b)==1376 and a[:320]==b[:320]
    assert digest("obj/q4_strip.bin")=="54fb37a6c9fa483e5139db6bf638974c54c4e39c89e6843e5e0354e8a107eaca"
    assert digest("obj/q4i.bin")=="ac5c08eef49de826ea064dab1868962a9bcfa792302c2384346447715baaab14"
""" + s[s.index("    syms={}"):].replace("emu,rom,control_elf,","emu,rom,")
    return s + r"""
def diagnostic():
    events=[list(map(int,l.split(",")[2:])) for l in Path("ares.log").read_text().splitlines()
            if l.startswith(("QW,D,","QW,F,"))]
    assert len(events)==40
    samples=[]
    for j in range(4):
        test,arm,lo,joined,hi=events[10*j]
        rows=events[10*j+1:10*j+10]
        assert (test,arm)==divmod(j,2) and [i for i,*_ in rows]==list(range(9))
        stamps=[lo]+[t for row in rows for t in row[1:]]+[joined,hi]
        assert all(a<b for a,b in zip(stamps,stamps[1:]))
        wait=[b-a for _,a,b,c,d in rows]
        work=[d-c for _,a,b,c,d in rows]
        samples.append(dict(test=test,arm=arm,wall=hi-lo,drain=hi-joined,
            last_join_through_drain=hi-rows[-1][1],
            signal=sum(wait[:-1]),halt_check=wait[-1],fold=sum(work),final_fold=work[-1],
            other=joined-lo-sum(work)-sum(wait),endpoints=[lo,joined,hi],brackets=rows))
    return samples

def fast_path():
    hot=Path("cpu.lst").read_text().rsplit("<q4w_reduce>:",1)[1]
    mnemonics=[]
    for l in hot.splitlines():
        v=l.split()
        if not v: continue
        mnemonics.append(v[2])
        if len(mnemonics)>1 and mnemonics[-2]=="jr": break
    counts=Counter(mnemonics)
    assert [counts[k] for k in ("bne","jr","cvt.s.w","mul.s","sub.s","add.s")]==[1,1,16,24,8,8]
    return dict(normal_instructions=len(mnemonics),ops=counts)

result=audit(dict(arm0="qi",arm1="Q4W",physical=False),None,None)
result.update(cold_single=diagnostic(),q4w_lean=fast_path())
print(json.dumps(result,indent=2))
"""


def main(mode):
    if mode=="audit":
        return qi.base.mac(BUILD,"python3","-B","-",data=audit_program())
    if mode=="ares":
        with patch.object(qi.base,"BUILD",BUILD):
            qi.main(mode)
            return qi.base.mac(BUILD,"python3","-B","-",
                data='from pathlib import Path\nassert Path("ares.log").read_text().splitlines()[-2]=="QI,END,cases=52,bad=0"')
    if mode not in ("host","build"):
        raise ValueError(mode)
    k=pair(qi.kernel())
    c=checks()
    control=qi.issue.microcode()
    with (patch.object(qi.base,"BUILD",BUILD),patch.object(qi,"checks",return_value=c),
          patch.object(qi,"kernel",return_value=k),patch.object(qi.qs,"microcode",return_value=control),
          patch.object(qi.issue,"microcode",return_value=qw.microcode())):
        qi.main(mode)


if __name__=="__main__":
    main(sys.argv[1])
