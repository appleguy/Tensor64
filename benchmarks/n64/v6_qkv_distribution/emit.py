"""V6QD. Keep the V6QX layer and measure two distributions in one linked path."""
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
DONOR=HERE.parent/"v6_qkv_context"
SOURCE="78feca678bbeb2612481e66f1880545a42fe3070"
NAME="v6_qkv_distribution"
MAC_PIN="v6-qkv-distribution-20261228"
CASES=84


def donor(name):
    source=DONOR/(name+".py")
    if source.read_bytes()!=subprocess.check_output(
        ["git","show",f"{SOURCE}:benchmarks/n64/{DONOR.name}/{name}.py"],cwd=HERE):
        raise ValueError(f"changed V6QX input {name}")
    spec=spec_from_file_location("qd_"+name,source)
    mod=module_from_spec(spec)
    saved=sys.modules.get("emit")
    try:
        if name!="emit":
            sys.modules["emit"]=ctx
        spec.loader.exec_module(mod)
    finally:
        if saved is None:
            sys.modules.pop("emit",None)
        else:
            sys.modules["emit"]=saved
    return mod


ctx=donor("emit")
once=ctx.once
PLAN=ctx.PLAN.replace("diag_first=44","diag_first=80")
LIVES=ctx.LIVES


def inputs(src):
    # The sealed unit fixture hard-codes inv=+/-127. After rescaling,
    # the first index is still the first maximum but is not +/-1.
    src=once(src,"const float inv = s == 1 ? 127.0f : -127.0f;",
             "const float inv = -127.0f / inputs[s][0];")
    # k_fixture calls make_fixture before restoring the one shared input.
    # Scale that restored input exactly once. No changes to the weights,
    # including packet metadata, cart addresses, activation codec, or PI.
    src=once(src,"static void k_fixture(shape p, unsigned band)",
             """static bool representative;
static const float magnitude=0x1p-6f;
enum { EXP_UP=4 };

static void k_fixture(shape p, unsigned band)""")
    src=once(src,"""        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
    }
    fixture_salt = (0x125ae5u*band)^0x149d1bu;""",
             """        inputs[s][0] = s == 1 ? -1.0f : 1.0f;
        if (representative)
            for (unsigned j=0;j<K;++j)
                inputs[s][j]*=magnitude;
    }
    fixture_salt = (0x125ae5u*band)^0x149d1bu;""")
    return once(src,"(key&0x8000)|0x2c00|(key&0x3ff)",
                "(key&0x8000)|(0x2c00+(representative && !side ? EXP_UP*0x400u : 0))|(key&0x3ff)")


def census(src):
    # Count the scalar reference's exact inputs before subtracting the max.
    # Keep the guest's actual timed softmax and QK loops uninstrumented.
    src=once(src,"static inline void tb_v6_scalar(", """
typedef struct {unsigned terms,skip,zero,far,wide;} branch_counts;
static branch_counts distribution;
static void record_scores(const float *p,int live)
{
    float high=p[0];
    for (int i=1;i<live;++i)
        if (p[i]>high) high=p[i];
    for (int i=0;i<live;++i) {
        const float z=p[i]-high;
        ++distribution.terms;
        distribution.skip+=z < -80.0f;
        distribution.zero+=z==0.0f;
        distribution.far+=z >= -80.0f && z < -0.69314718f;
        distribution.wide+=z >= -80.0f && z <= -0x1.0a2b24p0f;
    }
}
static inline void tb_v6_scalar(""")
    src=once(src,"            softmax(scores3, live);",
             "            record_scores(scores3,live);\n            softmax(scores3, live);")
    return once(src,"    tb_v6_scalar(q_ref,",
               "    distribution=(branch_counts){0};\n    tb_v6_scalar(q_ref,")


def compose(kind):
    for item in ("context.h","oracle.inc"):
        ctx.layer.pinned(SOURCE,DONOR.name,item)
    src=ctx.compose(kind)
    if kind in ("host","guest"):
        src=census(inputs(src))
        src=once(src,"CASES=46",f"CASES={CASES}")
        src=once(src,"PASS_LEN=11","PASS_LEN=20")
        start=src.index("static void set_case(")
        stop=src.index("\n}",start)+2
        src=src[:start]+"""static void set_case(unsigned id)
{
    static const int span[10]={4,16,32,34,48,64,65,96,127,128};
    const unsigned col=id%PASS_LEN;
    const unsigned j=id/PASS_LEN%2 ? PASS_LEN-1-col : col;
    static const volatile bool fixed=false;
    control34=fixed;
    representative=j%2;
    live_rows=id<N_LEAN ? span[j/2] : id<N_LEAN+2 ? 34 : 65;
}"""+src[stop:]
        letter="r" if kind=="guest" else "t"
        src=once(src,'"'+letter*46+'"','"'+letter*CASES+'"')
    if kind=="guest":
        src=src.replace("cases=46","cases=84")
        src=once(src,ctx.PLAN,PLAN)
        src=once(src,"reader=%c\\n","reader=%c,dist=%c\\n")
        src=once(src,"live_rows,control34 ? 'c' : 't');",
                 "live_rows,control34 ? 'c' : 't',representative ? 'r' : 'q');")
        src=once(src,'    debugf("V6QX,CHECK,',r'''    debugf("V6QX,BRANCH,id=%u,terms=%u,skip=%u,zero=%u,far=%u,wide=%u\n",
           id,distribution.terms,distribution.skip,distribution.zero,distribution.far,distribution.wide);
    debugf("V6QX,CHECK,''')
        src=once(src,"if (!ok)\n        fail(\"layer_oracle\");",
                 "if (!ok || distribution.terms!=12u*live_rows || (representative && distribution.skip))\n"
                 "        fail(\"layer_oracle\");")
    return (src.replace(ctx.NAME,NAME).replace("V6QX,","V6QD,")
            .replace("v6qx28","v6qd28").replace("T64 V6 QKV Context","T64 V6 QKV Distribution"))


if __name__=="__main__":
    print(compose(sys.argv[1]),end="")
