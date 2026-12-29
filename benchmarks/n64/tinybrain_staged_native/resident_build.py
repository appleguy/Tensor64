"""TBM3 with demand-filled tied Q6 head in exclusive cartridge SDRAM."""
import re
import sys
import build
from three_build import three, edit, configure


def backend(data):
    marker="static inline int v8_image_c_begin("
    data=edit(data,marker,(build.HERE/"resident.inc").read_text()+"\n"+marker)
    data=edit(data,"c->guard[0]=v8c_peek(c,V8C_CART-4);","""c->guard[0]=v8c_peek(c,V8C_CART-4);
    rh.lo=v8c_peek(c,RH_CART-4);
    rh.hi=v8c_peek(c,RH_END);""")
    i=data.index("    uint32_t t=v8c_clock(), bytes=")
    j=data.index("    data_cache_hit_writeback_invalidate",i)
    data=data[:i]+"""    uint32_t bytes=sectors*512u;
    unsigned source;
    bool hit;
    int head=rh_address(lba,sectors,&source,&hit);
    if (head<0) return v8c_fail(c,171);
    uint32_t t=v8c_clock(),selected=t,ready=t;
    if (!hit) {
        if (!v8c_command(c,'I',lba,0)) return v8c_fail(c,6);
        selected=v8c_clock();
        if (!v8c_command(c,'s',source,sectors)) return v8c_fail(c,7);
        ready=v8c_clock();
        ++c->stages;
    }
"""+data[j:]
    data=edit(data,"dma_read_raw_async(ram,V8C_CART,bytes);","dma_read_raw_async(ram,source,bytes);")
    data=edit(data,"++c->calls;","if (head) rh_publish(hit,bytes);\n    ++c->calls;")
    data=edit(data,"c->guard[0]!=v8c_peek", """rh.lo!=v8c_peek(c,RH_CART-4) || rh.hi!=v8c_peek(c,RH_END) ||
            c->guard[0]!=v8c_peek""")
    return edit(data,"c->calls!=c->stages","c->calls!=c->stages+rh.hits")


def resident(unit,data):
    data=three(unit,data)
    if unit.name!="native.c":
        return data
    data=backend(data)
    data=edit(data,"static counter mark[6];","static __typeof__(rh) resident_mark[6];\nstatic counter mark[6];")
    data=edit(data,"tbmt_mark(i,mark[i].tick);","""tbmt_mark(i,mark[i].tick);
    resident_mark[i]=rh;
    if (i && rh.visited!=(i==1 ? 0u : 308u)) v8c_fail(&controller,172);
    rh.phase=i;
    rh.visited=0;""")
    data=edit(data,"report_ops(i);",r'''const __typeof__(rh) *l=&resident_mark[i],*r=l+1;
    debugf(TAG ",RES,i=%u,fills=%u,hits=%u,fill_bytes=%u,hit_bytes=%u,ready=%u\n",i,
        r->fills-l->fills,r->hits-l->hits,r->fill_bytes-l->fill_bytes,
        r->hit_bytes-l->hit_bytes,r->filled);
    report_ops(i);''')
    return (data.replace("TBM3,","TBRH,").replace('"TBM3"','"TBRH"')
            .replace('"tbm328"','"tbrh28"')
            .replace('"tinybrain_staged_three"','"tinybrain_staged_resident"'))


def check_lookup():
    entries=re.findall(r"^\{(\d+)u,(\d+)u,(\d+)u,(\d+)u,768u,(\d+)u,2u\},",
                       build.EXTRA["v8_lookup_generated.h"],re.M)
    heads=[tuple(map(int,e)) for e in entries if int(e[0])<32000]
    expected=[(i*104,1505+i*128,65520,65536,104) for i in range(307)]
    if heads!=expected+[(31928,40801,45360,45568,72)]:
        raise ValueError("tied head map")


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-20261228"
    build.NAME="tinybrain_staged_resident"
    {"build":lambda:build.build(mixed=True,adapt=resident),
     "ares":lambda:build.ares("TBRH")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
