"""Reuse the complete V6KA fixture and vary only append order and reader."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_attention_append"
PIN = "dfc534b54002054ec604e071a42a5d1f97b6d97d"


def read(name):
    return (HERE / name).read_text()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one pinned span: {old}")
    return source.replace(old,new)


def donor(name):
    for file in ("emit.py","fixture.h","expanded.h","guest.c","host.c"):
        pinned = subprocess.check_output(
            ["git","cat-file","blob",f"{PIN}:benchmarks/n64/v6_attention_append/{file}"],
            cwd=HERE,text=True)
        if pinned != (DONOR / file).read_text():
            raise ValueError(f"changed attention fixture donor: {file}")
    return subprocess.check_output([sys.executable,"-B","emit.py",name],cwd=DONOR,text=True)


def guest():
    source = donor("guest.c")
    marker = "typedef struct {\n    uint32_t append_start"
    source = replace(source,marker,read("paired.h")+"\n"+marker)
    start = source.index("        if (arm == 'h')\n            tb_v6_grouped_qk")
    end = source.index("        const uint32_t d = count();",start)
    source = source[:start]+"""        if (arm == 't')
            tiled_keys(q,kv,live);
        else
            expanded_keys(q,kv,live,0);
        const uint32_t b = count();
        tb_v6_grouped_softmax(scores,CAP,live);
        const uint32_t c = count();
        if (arm == 't')
            tiled_values(dst,kv,live);
        else
            expanded_values(dst,kv,live,0);
"""+source[end:]
    changes = (
        ("arm == 'h' ? append_h : append_f","arm == 'i' ? append_f : append_split"),
        ("arm == 'h' ? lean_h : arm == 'f' ? lean_f : lean_u","arm == 't' ? lean_t : lean_f"),
        ('{"main","unroll","diag"}','{"reader","bridge","diag"}'),
        ('{"hffhfhhf","huuh","hfu"}','{"fttftfft","iffi","ift"}'),
        ("main=hffhfhhf,unroll=huuh","reader=fttftfft,bridge=iffi"),
        ('"v6_attention_append","v6ka28"','"v6_attention_tiles","v6kt28"'),
        (".phase=\"V6 KV append\"", ".phase=\"V6 paired attention\""),
        ("BOOT,build=v6ka28","BOOT,build=v6kt28"),
    )
    for old,new in changes:
        source = replace(source,old,new)
    return source.replace("V6KA,","V6KT,")


def host():
    source = donor("host.c")
    source = replace(source,"int main(void)",read("paired.h")+read("host.inc")+"\nint main(void)")
    source = replace(source,'const char *arms = "hfu";','const char *arms = "hfuift";')
    source = replace(source,"{lean_h,lean_f,lean_u}","{lean_h,lean_f,lean_u,lean_f,lean_f,lean_t}")
    source = replace(source,"                append(arms[arm],live-1);","""                if (arm >= 4)
                    append_split(live-1);
                else
                    append(arms[arm],live-1);
                if (arms[arm] == 't' && !verify_scores(live))
                    return 1;""")
    source = replace(source,"            append_f(pos);","            append_split(pos);")
    return source.replace("V6KA,HOST","V6KT,HOST")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest.c":
        output = guest()
    elif name == "host.c":
        output = host()
    elif name == "rules":
        output = donor(name).replace("v6_attention_append","v6_attention_tiles").replace(
            "T64 V6 KV Append","T64 V6 Paired Attn")
    else:
        output = donor(name)
    print(output)
