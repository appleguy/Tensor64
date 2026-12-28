"""Read the pinned TinyBrain arithmetic and registered SDK support in place."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ATTENTION = HERE.parent / "v6_attention_v1"
TB = "47c2b0cf2fec640a37727143a5a9f2f576feb8d3"
ATTN = "6a4f7c0df8c43a56c2c2657d38d408934551187a"
COUNT = "8e8f8e8de95de2f7108ef13ee84cef6477397c1e"


def pinned(pin, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{pin}:benchmarks/n64/{name}"], cwd=HERE, text=True,
    )


def section(s, start, end):
    a = s.index(start)
    return s[a:s.index(end, a)]


def reference():
    src = pinned(TB, "tinybrain/tinybrain.c")
    norm = section(src, "        const float *state = tile[t].residual;", "\n    }\n    return")
    norm = norm.replace("tile[t].residual", "residual").replace("tile[t].x[i]", "normalized[i]")
    norm = norm.replace("from_bits(u32(buffer + i * 4))", "load_be(norm_weights + i * 4)")
    scores = section(src, "    for (int e = 0; e < EXPERTS; ++e) {\n        float y = 0;",
                     "    /* Softmax of the top four logits")
    scores = scores.replace("buffer + e * D * 4", "router_weights[e]")
    scores = scores.replace("s->x[i] * from_bits(u32(w + i * 4))", "normalized[i] * load_be(w + i * 4)")
    scores = scores.replace("weights[e] = y;", "logits[e] = y;")
    softmax = section(src, "static void softmax(", "\n#if")
    assert "load_be" in norm and "load_be" in scores and "logits[e]" in scores
    return ("static __attribute__((noinline)) void norm_exact(void) {\n" + norm + "\n}\n" +
            "static __attribute__((noinline)) void scores_exact(void) {\n" + scores + "}\n" + softmax)


def support(name):
    for f in ("emit.py", "Makefile"):
        if (ATTENTION / f).read_text() != pinned(ATTN, f"v6_attention_v1/{f}"):
            raise ValueError(f"Attention build donor changed: {f}")
    if name == "rules":
        return ((ATTENTION / "Makefile").read_text().replace("v6_attention_v1", "v6_early_router")
                .replace("attention_host", "early_router_host").replace("FP16 Attention", "Early Router")
                .replace("STRICT := -O3", "STRICT := -O2"))
    return subprocess.check_output([sys.executable, "-B", "emit.py", name], cwd=ATTENTION, text=True)


def local(name):
    return (HERE / name).read_text()


if __name__ == "__main__":
    name = sys.argv[1]
    if name in ("host", "guest"):
        src = "\n".join((local("fixture.inc"), reference(), local("stages.inc")))
        if name == "guest":
            sdk = "\n".join(support("sdk/" + f) for f in ("crash_recovery.h", "common/t64_status.h"))
            stamps = pinned(COUNT, "v6_consumer_count/count.h").split(
                "typedef struct { unsigned raw, early", 1
            )[0]
            out = "\n".join(("#include <libdragon.h>", sdk, src, stamps, local("guest.inc")))
        else:
            out = src + local("host.inc")
    else:
        out = support(name)
    print(out)
