"""TBRX. Fixed geometry quotas, chosen by each live prefill layer."""
import re
import sys
import build
from generate_v8_lookup import band_key
from resident_attention_build import attention, configure, check_lookup, edit

WINDOWS=((0x100000,0x800000,9),(0x1b40000,0x2000000,6),
         (0x2020000,0x2200000,2),(0x2e00000,0x3800000,13))


def ranges():
    for lo,hi,count in WINDOWS:
        for i in range(count):
            start=lo+2048+i*0xc0000
            if not lo<=start-4<start+784384<hi-3:
                raise ValueError("expert slot guards")
            yield start


def expert_map():
    entries=re.findall(r"^\{(\d+)u,(\d+)u,(\d+)u,(\d+)u,(\d+)u,64u,(\d+)u\},?",
                       build.EXTRA["v8_lookup_generated.h"],re.M)
    by_key={int(key):tuple(map(int,fields)) for key,*fields in entries}
    result=[]
    for layer in range(12):
        bases=[]
        half=layer in (0,3,6,9,10,11)
        for role in (5,6,7):
            start=by_key[band_key(layer,role,0,0)][0]
            bands=12 if role==7 else 8
            shape=(28416,28672,768,1) if role!=7 else (
                (26880,27136,512,2) if half else (18944,18944,512,1))
            for expert in range(24):
                for j in range(bands):
                    fields=by_key[band_key(layer,role,expert,j*64)]
                    if fields!=(start+(expert*bands+j)*shape[1]//512,*shape):
                        raise ValueError("expert lookup mismatch")
            bases.append(start+16136448)
        result.append("{{%d,%d,%d},%d}"%(*bases,53 if half else 37))
    return ",".join(result)


def backend(data):
    body=(build.HERE/"resident_expert.inc").read_text()
    body=edit(body,"RX_SLOT_BASES",",".join(hex(0x10000000+a) for a in ranges()))
    body=edit(body,"RX_MAP_ROWS",expert_map())
    marker="static inline int v8_image_c_begin("
    data=edit(data,marker,body+"\n"+marker)
    data=edit(data,"rh.lo=v8c_peek","(void)rx_guards(c,false);\n    rh.lo=v8c_peek")
    data=edit(data,"rq.lo!=v8c_peek","!rx_guards(c,true) || rq.lo!=v8c_peek")
    data=edit(data,"int head=owner==3", """int head=(owner==5 || owner==7) ? rx_address(lba,sectors,&source,&hit) :
        owner==3""")
    data=edit(data,"if (head==1) rh_publish","if (head>=3) rx_publish(head,hit,bytes);\n    if (head==1) rh_publish")
    return edit(data,"c->stages+rh.hits+rq.hits","c->stages+rh.hits+rq.hits+rx_hits")


def expert(unit,data):
    data=attention(unit,data)
    if unit.name!="native.c":
        return data
    data=backend(data)
    marker="extern enum v8x_result __real_v8x_execute("
    data=edit(data,marker,(build.HERE/"expert_plan.inc").read_text()+"\n"+marker)
    data=edit(data,"enum v8x_result rc=__real_v8x_execute(",
              "if (!rx_plan(p)) return V8X_READ;\n    enum v8x_result rc=__real_v8x_execute(")
    data=edit(data,"rh.phase=i;","""if (i>=2 && (rx_layers!=12 || rx_next!=rx_limit ||
        rx_alloc!=RX_SLOTS || rx_ready!=(1u<<RX_SLOTS)-1)) v8c_fail(&controller,174);
    rx_layers=0;
    rh.phase=i;""")
    data=edit(data,"report_ops(i);",r'''const struct rx_counts *x=rx_count+i;
    debugf(TAG ",EXP,i=%u,fills=%u,hits=%u,bypass=%u,fill_bytes=%u,hit_bytes=%u,bypass_bytes=%u\n",
        i,x->fills,x->hits,x->bypass,x->fill_bytes,x->hit_bytes,x->bypass_bytes);
    if (i) for (unsigned j=0;j<12;j++)
        debugf(TAG ",USED,i=%u,layer=%u,pin=%u,used=%u\n",i,j,rx_chosen[j],rx_used[i][j]);
    report_ops(i);''')
    return (data.replace("TBRQ,","TBRX,").replace('"TBRQ"','"TBRX"')
            .replace('"tbrq28"','"tbrx28"')
            .replace('"tinybrain_staged_resident_attention"','"tinybrain_staged_resident_expert"'))


if __name__=="__main__":
    configure("all")
    check_lookup()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-resident-expert-20261228"
    build.NAME="tinybrain_staged_resident_expert"
    {"build":lambda:build.build(mixed=True,adapt=expert)}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
