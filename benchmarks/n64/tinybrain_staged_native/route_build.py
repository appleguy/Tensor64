"""TBMA plus the actual four ordered expert IDs per position and layer."""
import sys
import build
from all_build import all_variant, configure, edit


def route_variant(unit,data):
    data=all_variant(unit,data)
    if unit.name=="tinybrain.c":
        # TB_ROUTE disables TB_LAST_ONLY. Keep final-layer pruning intact.
        before="static int mix(int layer, int count) {"
        data=edit(data,before,"""
#ifndef TB_LAST_ONLY
#error final-layer pruning required
#endif
extern char tbj_routes[2][12][93];
"""+before)
        return edit(data,"route(&tile[t]);", """route(&tile[t]);
        if ((position!=0 && position!=23) || count!=(position ? 1 : layer==11 ? 1 : 23))
            return fail("route shape");
        for (unsigned r=0;r<4;r++)
            tbj_routes[position!=0][layer][4*t+r]=(char)('A'+tile[t].ffn.ids[r]);
        """)
    if unit.name!="native.c":
        return data
    data=edit(data,"static counter mark[4];","char tbj_routes[2][12][93];\nstatic counter mark[4];")
    data=edit(data,"report(j);",r'''report(j);
    for (unsigned i=0;i<2;i++) for (unsigned l=0;l<12;l++)
        debugf(TAG ",ROUTE,i=%u,layer=%u,start=%u,n=%u,ids=%s\n",i+1,l,
               i ? 23 : l==11 ? 22 : 0,i || l==11 ? 1 : 23,tbj_routes[i][l]);''')
    return (data.replace("TBMA,","TBJR,").replace('"TBMA"','"TBJR"')
            .replace('"tbma28"','"tbjr28"')
            .replace('"tinybrain_staged_mixed_all"','"tinybrain_staged_route"'))


def run(target,tag,variant):
    configure("all")
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-"+target+"-20261228"
    build.NAME="tinybrain_staged_"+target
    {"build":lambda:build.build(mixed=True,adapt=variant),
     "ares":lambda:build.ares(tag)}[sys.argv[1]]()


if __name__=="__main__":
    run("route","TBJR",route_variant)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
