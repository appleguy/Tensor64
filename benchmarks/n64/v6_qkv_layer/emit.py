"""Compose the sealed V6QO fixture, aligned layer-3 map and ordered V6 readers."""
from pathlib import Path
import re
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = HERE.parents[2]
NAME = "v6_qkv_layer"
MAC_PIN = "v6-qkv-layer-20261228"
OWNED = "62ef97ee28215f2468029af395e7cfcca6752e9c"
TRAIN = "323ab8a520ee6c782d3a09f26301779266ecabd8"
ATTN = "440c8929e31e2cbc5c06c9f48c7e7721b9de6ac0"
POSITION = "22ff7c1d3737df459abbc3b1be96a5405f1ad6e3"
BOUNDARY = "ab759a87ef38fae2bc35e6770e6c22064f5fee27"
STRIPE = "564ca1be8137cbfff45ded8b2fff6630307f23b5"
RELOC = 0x1BA0000


def blob(ref, file):
    return subprocess.check_output(["git","show",f"{ref}:{file}"],cwd=REPO,text=True)


def pinned(ref, folder, file):
    path = (BENCH / folder / file).relative_to(REPO)
    data = blob(ref,path)
    if (REPO / path).read_text()!=data:
        raise ValueError(f"donor drift: {path}")
    return data


def once(src, old, new):
    if src.count(old)!=1:
        raise ValueError(f"expected one {old!r}")
    return src.replace(old,new,1)


def window(src, start, end):
    lo=src.index(start)
    return src[lo:src.index(end,lo)]


def local(file):
    return f'\n#line 1 "{file}"\n'+(HERE/file).read_text()+"\n"


def cuts():
    sys.path.insert(0,str(REPO))
    path="codesign/event_sim/v6_qkv_boundary.py"
    if (REPO/path).read_text()!=blob(BOUNDARY,path):
        raise ValueError("aligned map drift")
    from codesign.event_sim import v6_qkv_boundary as b
    table=b.parts_at(b.aligned(relocate_l0=True)[3])
    old=b.guest(pinned(TRAIN,"v6_qkv_train","plan.h"))
    delta=table["Q0"][0][0]-old["Q0"][0][0]
    assert delta%0x20000==0
    assert all(table[k]==[(src+delta,off,n) for src,off,n in v] for k,v in old.items())
    return table


def plan(src):
    table=cuts()
    ordered=[*table]
    assert ordered==[*(f"Q{i}" for i in range(12)),*(f"K{i}" for i in range(4)),
                     *(f"V{i}" for i in range(4)),*(f"O{i}" for i in range(12))]
    pieces=[]
    first=[]
    for i,name in enumerate(ordered):
        first.append(len(pieces))
        pieces.extend(f"    P({i},{a:x},{off},{n})," for a,off,n in table[name])
    first.append(len(pieces))
    assert len(pieces)==39 and first[21]==26
    block=window(src,"static const cut cuts[]", "static const uint8_t train[]")
    replacement=("static const cut cuts[] = {\n"+"\n".join(pieces)+"\n};\n#undef P\n"
                 +"static const uint8_t first[] = {"+",".join(map(str,first))+"};\n")
    src=once(src,block,replacement)
    src=once(src,"N_BAND=21","N_BAND=32")
    src=once(src,"PAGE=0x20000, TRAIN_ASSET=0x81000, RELOC=0x01bc0000",
             f"PAGE=0x20000, TRAIN_ASSET=0x81000, RELOC=0x{RELOC:08x}")
    src=once(src,"BYTES=611328, LENS=24","BYTES=611328, TRAIN_LENS=24, LENS=37, O_BYTES=312576")
    src=once(src,"sizeof cuts/sizeof cuts[0] == 26 && sizeof train == LENS",
             "sizeof cuts/sizeof cuts[0] == 39 && sizeof train == TRAIN_LENS")
    src=once(src,"return grouped || band == O0 ? 0 : band%4;",
             "return band>=O0 ? (band-O0)%4 : grouped ? 0 : band%4;")
    for old,new in [("uint32_t seen=0;","uint64_t seen=0;"),
                    ("seen&(1u<<i)","seen&(UINT64_C(1)<<i)"),
                    ("seen|=1u<<i","seen|=UINT64_C(1)<<i")]:
        src=once(src,old,new)
    return src


def numerics():
    pinned(POSITION,"v6_position_append","emit.py")
    code=runpy.run_path(str(BENCH/"v6_position_append"/"emit.py"))["numerics"]()
    # The projection emitter already owns its half decoder and from_bits.
    code=code[code.index("static uint16_t to_half("):]
    tb=blob("47c2b0cf2fec640a37727143a5a9f2f576feb8d3",
            "benchmarks/n64/tinybrain/tinybrain.c")
    code+=window(tb,"static void softmax(", "#if defined(TB_V8) && !defined(TB_SCALAR_ATTENTION)")
    code+=blob("6a4f7c0df8c43a56c2c2657d38d408934551187a",
               "benchmarks/n64/tinybrain/v6_fp16_attention.h")
    expanded=pinned("5fd0ec0cc8f81b73da8fa0e820752124d3a94f32",
                    "v6_attention_append","expanded.h")
    # Donor defines BLOCK=34 for Q8 records, WIDTH is local to attention.
    code+=re.sub(r"\bBLOCK\b","KV_BLOCK",expanded)
    paired=pinned(ATTN,"v6_attention_tiles","paired.h")
    return re.sub(r"\bGROUP\b","ATTN_GROUP",code+window(paired,"/* Each score", "static inline void tiled_keys(")).replace("bits_of(x)", "bits(x)")


def reader():
    return once(local("reader.h"), '#include "numerics.inc"', numerics())


def generic_q4(src):
    prep=window(src,"static void prepare(shape p)", "static void reference(")
    prep_new=once(prep,"static void prepare(shape p)","static void prepare_from(shape p,const float xrow[3][K])")
    prep_new=prep_new.replace("inputs[s][j]","xrow[s][j]")
    src=once(src,prep,prep_new+"static void prepare(shape p) { prepare_from(p,inputs); }\n\n")
    ref=window(src,"static void reference(shape p)", "static int32_t value(")
    pos=ref.index("\n}",ref.index("static void reference(shape p)"))+3
    original=ref[:pos]
    generic=once(original,"static void reference(shape p)","static void output_reference(shape p,const float xrow[3][K])")
    generic=once(generic,"        /* Synthetic rows put their unique signed maximum in position zero. */\n"
                 "        const float inv = s == 1 ? 127.0f : -127.0f;",
                 """        float peak=0.0f;
        for (unsigned j=0;j<K;++j)
            if (fabsf(xrow[s][j])>fabsf(peak))
                peak=xrow[s][j];
        const float inv=peak==0.0f ? 0.0f : -127.0f/peak;""")
    generic=generic.replace("inputs[s][j]","xrow[s][j]")
    generic=once(generic,"                int w = code","                if (q>127) q=127;\n                int w = code")
    generic=once(generic,"const float da = 1.0f / inv","const float da = inv==0.0f ? 0.0f : 1.0f / inv")
    return once(src,original,original+"\n\n"+generic+"\n")


def compose(kind):
    for name in ("emit.py","lease.h","owned.inc"):
        pinned(OWNED,"v6_qkv_owned",name)
    src=runpy.run_path(str(BENCH/"v6_qkv_owned"/"emit.py"))["compose"](kind)
    if kind=="rules":
        return src.replace("v6_qkv_owned",NAME).replace("T64 V6 QKV Owned","T64 V6 QKV Layer")
    if kind not in ("host","guest"):
        return src
    src=plan(src)
    src=generic_q4(src)
    if kind=="host":
        top=max(a+n for v in cuts().values() for a,_,n in v)-RELOC
        src=once(src,"0x142000+Q_BYTES-TRAIN_ASSET",f"0x{top:x}-TRAIN_ASSET")
        src=once(src,'#line 1 "host.inc"',reader()+local("oracle.h")+'\n#line 1 "host.inc"')
        src=once(src,'    puts("V6QO,HOST,', '    if (host_layer()) return 9;\n    puts("V6QL,HOST,')
        return src

    src=once(src,"unsigned weight_lines;", "unsigned weight_lines,o_lines;")
    src=once(src,"if (timed && r->full) {", """if (timed && (r->full || p->band==O0+4 || p->band==O0+8)) {""")
    src=once(src,"            r->weight_lines+=is_v(p->band) ? V_LINES : Q_LINES;",
             """            if (p->band<=O0)
                r->weight_lines+=is_v(p->band) ? V_LINES : Q_LINES;
            else
                r->o_lines+=Q_LINES;""")
    own=src.index('#line 1 "owned.inc"')
    src=src[:own] + reader()+local("oracle.h")+src[own:]
    src=once(src,"static unsigned lease_start,lease_land_end,lease_scratch_end;",
             "static unsigned lease_start,lease_land_end,lease_scratch_end;\n"
             "static unsigned const_lo,const_hi;")
    src=once(src,"    submit(CONST_AT,q4_const,sizeof q4_const,false);\n    wait_sp(DMA_FLAGS,0);\n    pre=",
             "    const_lo=count();\n    submit(CONST_AT,q4_const,sizeof q4_const,false);\n"
             "    wait_sp(DMA_FLAGS,0);\n    const_hi=count();\n    pre=")
    orig_run=window(src,"static __attribute__((noinline,noclone)) void run_case(",
                    "static unsigned check_guard(")
    src=once(src,orig_run,local("schedule.inc"))
    src=src[:src.index("/* First post-wall consumer of O0")]
    src=once(src,"static uint16_t expected_o_meta[24][16];\n","")
    src=once(src,"    const unsigned low=0x27df00-TRAIN_GUARD, limit=0x65cb40;",
             "    const unsigned low=KV_LOW-64, limit=0x65cb40;")
    # Reader code uses the fixed guarded gap; neither it nor the output can
    # alias the claimed weight leases.
    return (src+local("layer.inc")+"\n#endif\n").replace("V6QO,","V6QL,")


if __name__=="__main__":
    print(numerics() if sys.argv[1]=="numerics" else compose(sys.argv[1]),end="")
