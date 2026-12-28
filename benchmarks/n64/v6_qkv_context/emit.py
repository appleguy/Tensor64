"""Stream the sealed V6QL layer with a variable length two-block reader."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
DONOR=HERE.parent/"v6_qkv_layer"
LAYER="1622d87e025211a4bf50241b1d3b33372bed335e"
NAME="v6_qkv_context"
MAC_PIN="v6-qkv-context-20261228"
LIVES="4/16/32/34/48/64/65/96/127/128"
CASES=46
PLAN=(f"layer=3,lives={LIVES},passes=4,diag_first=44,low=0x15d3e0,high=0x0b9420,"
      "qkv_lens=24,qkv_bytes=611328,o_lens=13,o_bytes=312576")


def module(name, imports=None):
    """Use the checked layer helpers in place. Keep their relative input paths."""
    source=DONOR/f"{name}.py"
    ref=subprocess.check_output(["git","show",f"{LAYER}:benchmarks/n64/v6_qkv_layer/{name}.py"],
                                 cwd=HERE)
    if source.read_bytes()!=ref:
        raise ValueError(f"V6QL donor changed: {source}")
    spec=spec_from_file_location("qxl_"+name,source)
    obj=module_from_spec(spec)
    other=sys.modules.get("emit")
    try:
        if imports is not None:
            sys.modules["emit"]=imports
        spec.loader.exec_module(obj)
    finally:
        if other is None:
            sys.modules.pop("emit",None)
        else:
            sys.modules["emit"]=other
    return obj


layer=module("emit")
once=layer.once


def local(name):
    return f'\n#line 1 "{name}"\n'+(HERE/name).read_text()+"\n"


def specialize(src):
    # In a mixed image GCC would otherwise share all three variable loops
    # with the nominally fixed control. Instantiate their sealed source with
    # the same constants as .238 and keep both readers behind one branch.
    pair=layer.window(src,"/* Each score", "_Static_assert(sizeof(block_kv)==")
    pair=pair.replace("int live, ","").replace("live","LIVE")
    pair=pair.replace("paired_qk(","paired_qk34(").replace("paired_av(","paired_av34(")
    a=src.index("static void softmax(")
    fixed=src[a:src.index("\n}",a)+3]
    fixed=once(fixed,"static void softmax(float *p, int count)",
               "static __attribute__((noinline)) void softmax34(float *p)").replace("count","LIVE")
    group=layer.window(src,"static inline void tb_v6_grouped_softmax(",
                       "static inline void tb_v6_grouped_av(")
    group=once(group,"tb_v6_grouped_softmax(float *score, int capacity, int live)",
               "fixed_grouped_softmax(float *score, int capacity)")
    group=once(group,"softmax(score + h * capacity, live);","softmax34(score + h * capacity);")
    at=src.index("static __attribute__((noinline)) void reader_t(")
    src=src[:at]+pair+fixed+group+src[at:]
    src=once(src,"paired_qk(q+h*ATTN_GROUP*WIDTH,(*kv)[0][h][0],LIVE,score);",
                 "paired_qk34(q+h*ATTN_GROUP*WIDTH,(*kv)[0][h][0],score);")
    src=once(src,"tb_v6_grouped_softmax(score,CAP,LIVE);","fixed_grouped_softmax(score,CAP);")
    return once(src,"paired_av((*kv)[1][h][0],LIVE,dst,score);",
                    "paired_av34((*kv)[1][h][0],dst,score);")


def reader(src):
    # Keep the sealed fixed append/reader as an in-binary live 34 control.
    start=src.index('#line 1 "oracle.h"')
    head=src[:start]
    tail=src[start:].replace("LIVE-1","live_rows-1").replace("pos<LIVE","pos<live_rows")
    tail=once(tail,"CAP,LIVE,attn_ref","CAP,live_rows,attn_ref")
    tail=once(tail,layer.window(tail,"static void seed_history(", "#ifndef N64"),
              local("oracle.inc"))
    return specialize(head)+local("context.h")+tail


def host(src):
    src=once(src,'static const char arms[] = "lttltlltlt";',
             'static const char arms[] = "'+"t"*CASES+'";')
    src=src.replace("noinline,noclone","noinline")
    src=once(src,"    if (host_layer()) return 9;", """    for (unsigned id=0;id<CASES;++id) {
        set_case(id);
        if (host_layer()) return 9;
    }""")
    src=once(src,"static block_kv kv;", "static block_kv kv,high;")
    src=once(src,"seed_history(&kv);","seed_history(&kv,0);\n    seed_history(&high,KV_BLOCK);")
    src=once(src,"    append_rounded(keys,v_ref,&kv);\n    reader_t(q,&kv,out,score);",
             """    if (control34) {
        if (live_rows!=34) return 4;
        append_rounded(keys,v_ref,&kv);
        reader_t(q,&kv,out,score);
    } else {
        append_live(keys,v_ref,&kv,&high,live_rows);
        reader_live(q,&kv,&high,out,score,live_rows);
    }""")
    src=once(src,"history_bad(&kv)","history_bad(&kv,0) || history_bad(&high,KV_BLOCK)")
    return once(src,'puts("V6QL,HOST_LAYER,live=34,reader=768,out=768,ok=1");',
                'printf("V6QL,HOST_LAYER,live=%d,reader=%c,out=768,ok=1\\n",live_rows,control34 ? \'c\' : \'t\');')


def ownership(src):
    src=once(src, 'static const char policies[]="frrfrffrfr";',
             'static unsigned heap_at,vi_at,frame_bytes;\nstatic const char policies[]="'+("r"*CASES)+'";')
    src=once(src,"const unsigned low=KV_LOW-64, limit=0x65cb40;",
             "const unsigned low=KV_HIGH-KV_PAD, limit=0x65cb40;")
    # Reserve both KV planes only if the actual status surface, the
    # current heap break and both guard lines fit. Keep sbrk ownership.
    src=once(src,"    if (get_memory_size()!=8388608 || !vi || vi+320u*512u*4u>low ||",
              """    heap_at=start;
    vi_at=vi;
    frame_bytes=t64_status_framebuffer_bytes();
    if (get_memory_size()!=8388608 || !vi || frame_bytes!=320u*128u*2u || vi+frame_bytes>start ||""")
    src=once(src,layer.window(src,"    memset(cached(KV_LOW-64)","    cached_poison(SCORES-64,"),
             """    for (int high=0;high<2;++high) {
        const unsigned base=high ? KV_HIGH : KV_LOW;
        memset(cached(base-KV_PAD),0xa5,KV_PAD);
        memset(cached(base+KV_SIZE),0xa5,KV_PAD);
        seed_history((block_kv *)cached(base),high*KV_BLOCK);
        data_cache_hit_writeback_invalidate(cached(base-KV_PAD),KV_SIZE+2*KV_PAD);
    }
""")
    src=once(src,"history_bad((const block_kv *)cached(KV_LOW));",
             "history_bad((const block_kv *)cached(KV_LOW),0)+\n"
             "                          history_bad((const block_kv *)cached(KV_HIGH),KV_BLOCK);")
    src=once(src,"    guard+=check_guard(cached(KV_LOW-64),64)",
             "    guard+=check_guard(cached(KV_HIGH-64),64)+check_guard(cached(KV_HIGH+KV_SIZE),64);\n"
             "    guard+=check_guard(cached(KV_LOW-64),64)")
    return src


def guest(src):
    src=ownership(src)
    src=once(src,"    append_rounded(keys,published.v,kv);",
             """    block_kv *upper=(block_kv *)cached(KV_HIGH);
    if (control34)
        append_rounded(keys,published.v,kv);
    else
        append_live(keys,published.v,kv,upper,live_rows);""")
    src=once(src,"    reader_t(q,kv,vmap.x,(float *)cached(SCORES));",
             """    if (control34)
        reader_t(q,kv,vmap.x,(float *)cached(SCORES));
    else
        reader_live(q,kv,upper,vmap.x,(float *)cached(SCORES),live_rows);""")
    src=once(src,"    init_frequency();\n    build_phase(live_rows-1);\n    oracle_layer();",
             "    init_frequency();")
    src=once(src,"        seed_layer();",
             """        set_case(id);
        k_fixture(shapes[0],0);
        set_value_fixture();
        build_phase(live_rows-1);
        oracle_layer();
        seed_layer();""")
    src=once(src,"id>=8,id>=8 ? 1 : id/4","id>=N_LEAN,id>=2*PASS_LEN")
    src=once(src,"weight_lines=%u,o_lines=%u\\n","weight_lines=%u,o_lines=%u,live=%d,reader=%c\\n")
    src=once(src,"time->o_mask,r->weight_lines,r->o_lines);",
             "time->o_mask,r->weight_lines,r->o_lines,live_rows,control34 ? 'c' : 't');")
    src=once(src,layer.window(src,'    debugf("V6QL,PLAN,','    debugf("V6QL,LEASE,'),
             f'    debugf("V6QL,PLAN,{PLAN}\\n");\n')
    src=once(src,"scratch_lines=%u\\n","scratch_lines=%u,heap=0x%08x,vi=0x%08x,frame=%u\\n")
    src=once(src,"lease_scratch_end,LAND_LINES,SCRATCH_LINES);",
             "lease_scratch_end,LAND_LINES,SCRATCH_LINES,heap_at,vi_at,frame_bytes);")
    return src.replace("cases=10,","cases=46,").replace("cases=10\\n","cases=46\\n")


def compose(kind):
    for name in ("layer.inc","schedule.inc","oracle.h","reader.h"):
        layer.pinned(LAYER,DONOR.name,name)
    src=layer.compose(kind)
    if kind in ("host","guest"):
        src=once(src,"CASES=10",f"CASES={CASES}")
        src=(host if kind=="host" else guest)(reader(src))
    return (src.replace("v6_qkv_layer",NAME).replace("V6QL,","V6QX,")
            .replace("v6ql28","v6qx28").replace("T64 V6 QKV Layer","T64 V6 QKV Context"))


if __name__=="__main__":
    print(compose(sys.argv[1]),end="")
