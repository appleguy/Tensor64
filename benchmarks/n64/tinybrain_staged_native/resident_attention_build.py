"""TBRQ: keep the full demand-filled Q6 head and add all 384 Q/K/V/O bands."""
import sys
import build
from resident_usb_build import usb_only, configure, check_lookup, edit


def attention_map():
    from planned_resident_build import PACKED_LBA, PACKED_SECTORS, manifest_entries
    by_key = manifest_entries(build.EXTRA["v8_lookup_generated.h"])
    lbas=[]
    last=0
    for layer in range(12):
        for role,bands in enumerate((12,4,4,12),1):
            for j in range(bands):
                sector,valid,padded,cols,rows,fmt=by_key[layer<<24 | role<<20 | j*64]
                shape=(52224,52224,3) if role==3 else (28416,28672,1)
                if (cols,rows)!=(768,64) or (valid,padded,fmt)!=shape:
                    raise ValueError("attention packet differs from V8 kernel shape")
                if (not 0<=sector<=PACKED_SECTORS-padded//512 or (j and sector!=last)):
                    raise ValueError("attention packet differs from packed matrix extent")
                last=sector+padded//512
                lbas.append(sector+PACKED_LBA)
    if len(set(lbas))!=384:
        raise ValueError("duplicate attention LBA")
    return lbas


def extend(data):
    text=(build.HERE/"resident_attention.inc").read_text()
    text=edit(text,"RQ_DEPLOYED_LBAS",",".join(map(str,attention_map())))
    pos=data.index("static inline int v8_image_c_begin(")
    data=data[:pos]+text+"\n"+data[pos:]
    data=edit(data,"rh.hi=v8c_peek(c,RH_END);","""rh.hi=v8c_peek(c,RH_END);
    rq.lo=v8c_peek(c,RQ_CART-4);
    rq.hi=v8c_peek(c,RQ_END);""")
    data=edit(data,"int head=rh_address","int head=owner==3 ? rq_address(lba,sectors,&source,&hit) : rh_address")
    data=edit(data,"if (head<0)", "if (head<0 || (head==1)!=(owner==9))")
    data=edit(data,"if (head) rh_publish(hit,bytes);","""if (head==1) rh_publish(hit,bytes);
    if (head==2) {
        ++rq.visited;
        if (hit) { ++rq.hits; rq.hit_bytes+=bytes; }
        else { ++rq.filled; ++rq.fills; rq.fill_bytes+=bytes; }
    }""")
    data=edit(data,"rh.lo!=v8c_peek", """rq.lo!=v8c_peek(c,RQ_CART-4) || rq.hi!=v8c_peek(c,RQ_END) ||
            rh.lo!=v8c_peek""")
    return edit(data,"c->stages+rh.hits","c->stages+rh.hits+rq.hits")


def attention(unit,data):
    data=usb_only(unit,data)
    if unit.name!="native.c":
        return data
    data=extend(data)
    data=edit(data,"resident_mark[6];","resident_mark[6],attention_mark[6];")
    data=edit(data,"resident_mark[i]=rh;","""resident_mark[i]=rh;
    attention_mark[i]=rq;
#if JG_ACTIVE_DEMAND
    if (i==2) {
        if (!rq_complete()) v8c_fail(&controller,173);
    } else
#endif
    if (i && rq.visited!=(i==1 ? 0u : RQ_BANDS)) v8c_fail(&controller,173);
    rq.visited=0;""")
    data=edit(data,"report_ops(i);",r'''l=&attention_mark[i]; r=l+1;
    debugf(TAG ",QKV,i=%u,fills=%u,hits=%u,fill_bytes=%u,hit_bytes=%u,ready=%u\n",i,
        r->fills-l->fills,r->hits-l->hits,r->fill_bytes-l->fill_bytes,
        r->hit_bytes-l->hit_bytes,r->filled);
    report_ops(i);''')
    return (data.replace("TBRH,","TBRQ,").replace('"TBRH"','"TBRQ"')
            .replace('"tbrh28"','"tbrq28"')
            .replace('"tinybrain_staged_resident_usb"','"tinybrain_staged_resident_attention"'))


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-attention-20261228"
    build.NAME="tinybrain_staged_resident_attention"
    {"build":lambda:build.build(mixed=True,adapt=attention)}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
