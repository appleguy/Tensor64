"""Link two isolated CPU fixtures from the pinned native and .388 sources."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
PIN = "ad3d6eb136c50e022886c87d338544b0dad89297"
LINK = "f424649f141a902a9ff920335afe882ce105815b"


def original(rev, name):
    return subprocess.check_output(["git", "show", f"{rev}:benchmarks/n64/{name}"],
                                   cwd=HERE, text=True)


def builder():
    path = N64/"tinybrain_packed_timed/run.py"
    if original(LINK, "tinybrain_packed_timed/run.py") != path.read_text():
        raise ValueError("changed link helper")
    spec = importlib.util.spec_from_file_location("tb_link", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def native(name):
    return original(PIN, "tinybrain/"+name)


def guest(base, live):
    src = native("tinybrain.c")

    def part(start, stop):
        i = src.index(start)
        return src[i:src.index(stop, i)]

    norm = part("static int norm(", "static float dot(")
    norm = norm.replace("    if (tb_read(offset, buffer, D * 4)) return -1;", "    (void)offset;")
    route = part("static void route(", "static int expert(")
    head, rank = route.split("    /* Softmax of the top four")
    dots = head[head.index("    for (int e = "):]
    pick = rank[rank.index("    for (int r = "):].rsplit("}", 1)[0]
    combine = part("        struct token_state *s = &tile[t];\n        for (int i = 0; i < D;", "    }\n    return 0;")
    activate = part("        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i];",
                    "        jobs[j] = (struct matvec)")
    rope = part("static void append_attention(", "    if (!query) return;")
    rope = rope.replace("    float *attended = tile[t].attn.attended;", "")+"}\n"
    common = [
        "#define TB_V8 1", native("tinybrain.h"),
        base.source(N64/"tinybrain_packed_kernels/packed_kernels.h"),
        base.source(N64/"crash_recovery.h"), base.source(N64/"sc64aux.h"),
        base.source(N64/"common/t64_status.h"),
        "#include <libdragon.h>\n#include <rsp.h>\n#include <math.h>\n#include <string.h>",
        part("enum {\n    D = 768", "static int down_type("),
        "static int position;\nstatic _Alignas(64) uint8_t buffer[BAND+SECTOR];",
        part("static uint32_t u32(", "/* Bind the selected file."),
        part("static uint16_t keys[", "static inline float scale_of("),
        norm, part("static void rotate(", "/* Only K and V").replace(
            '#include "v6_fp16_attention.h"', native("v6_fp16_attention.h")),
        rope, route,
    ]
    tag, cases = ("TBCL", 9) if live else ("TBCC", 13)
    name = "tinybrain_cpu_live" if live else "tinybrain_cpu_core"
    common.append(f'#define TAG "{tag}"\n#define CASES {cases}\n#define LABEL "{name}"\n'
                  f'#define BUILD "{tag.lower()}28"')
    common.append((HERE/"common.inc").read_text())
    unit = (HERE/("live.inc" if live else "core.inc")).read_text()
    for key, body in [("DOTS", dots), ("PICK", pick), ("COMBINE", combine), ("ACTIVATE", activate)]:
        unit = unit.replace("/* "+key+" */", body)
    return "\n".join(common+[unit])


def main(kind, action):
    if kind not in ("core", "live"):
        raise ValueError(kind)
    live = kind == "live"
    link = builder()
    base = link.donor()
    link.NAME = "tinybrain_cpu_"+kind
    link.BUILD = "/Volumes/NVM/T64-build/tinybrain-cpu-"+kind+"-20261228"
    link.guest = lambda base: guest(base, live)
    if action == "build":
        link.build(base)
    elif action == "ares":
        tag = "TBCL" if live else "TBCC"
        end = f"{tag},END,cases={9 if live else 13},runs=5,bad=0,drain=1"
        script = (base.donor("v6_k3_stripe/ares.sh")
                  .replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", link.BUILD)
                  .replace("v6_k3_stripe", link.NAME)
                  .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1", end)
                  .replace("V6KV,", tag+","))
        subprocess.run(["bash", "-ec", script], check=True)
    elif action == "guest":
        print(guest(base, live))
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(*sys.argv[1:])
