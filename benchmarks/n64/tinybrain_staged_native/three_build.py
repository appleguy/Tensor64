"""TBM3. Preserve the TBMA route and record up to three actual decisions."""
import sys
import build
from all_build import all_variant, edit, configure


def three(unit,data):
    data=all_variant(unit,data)
    if unit.name!="native.c":
        return data
    for name in ("landed_mark","mark","snap","extra"):
        data=edit(data,name+"[4]",name+"[6]")
    data=edit(data,"clocks[3][11]","clocks[5][11]")
    data=edit(data,"static counter mark[6];",
              (build.HERE/"three_steps.inc").read_text()+"\nstatic counter mark[6];")
    data=edit(data,"int first=-1, next=-1;", "int first=-1, tokens[3]={0}; unsigned steps=0;")
    i=data.index("    if (!bad) {",data.index("sample(2);"))
    j=data.index("#ifdef TB_PACKED_EXECUTOR",i)
    data=data[:i]+"""    if (!bad && decode_three(first,tokens,&steps,sample)) bad=5;
    unsigned end=2+steps, stop=TB_IS_STOP(steps ? tokens[steps-1] : first);
"""+data[j:]
    data=data.replace("extra[3][","extra[end][")
    data=edit(data,"extra[end][2]!=2","extra[end][2]!=steps+1")
    data=edit(data,"current.calls!=24","current.calls!=12*(steps+1)")
    data=edit(data,"(254+12)*4*16","(254+12*steps)*4*16")
    data=edit(data,"j<3;++j) report(j)","j<end;++j) report(j)")
    data=edit(data,"finish-mark[3].tick","finish-mark[end].tick")
    data=edit(data,"input=%d,next=%d,","steps=%u,stop=%u,t1=%d,t2=%d,t3=%d,")
    data=edit(data,"first,first,next,","first,steps,stop,tokens[0],tokens[1],tokens[2],")
    data=edit(data,r'steps=1,bad=0,drain=1,release=1\n");',
              r'steps=%u,stop=%u,bad=0,drain=1,release=1\n",steps,stop);')
    return (data.replace('TBMA,','TBM3,').replace('"TBMA"','"TBM3"')
            .replace('"tbma28"','"tbm328"')
            .replace('"tinybrain_staged_mixed_all"','"tinybrain_staged_three"'))


if __name__=="__main__":
    configure("all")
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-three-20261228"
    build.NAME="tinybrain_staged_three"
    {"build":lambda:build.build(mixed=True,adapt=three),
     "ares":lambda:build.ares("TBM3")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
