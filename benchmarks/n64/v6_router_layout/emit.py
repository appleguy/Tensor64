"""Build the .66 controls and SDK support from their original, pinned sources."""
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PIN = "9fce1e045ba636e88591c4b79b7e7881fb768af8"
DONOR = HERE.parent / "v6_early_router" / "emit.py"
ARMS = "arebsppsbera" * 2


def prior(file):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_early_router/{file}"],
        cwd=HERE, text=True,
    )


def fixture():
    src = prior("fixture.inc")
    src = src.replace('"soosossopppp"', f'"{ARMS}"')
    src = src.replace(
        "static _Alignas(64) uint8_t norm_weights[D*4], router_weights[EXPERTS][D*4];",
        """static _Alignas(64) float norm_native_weights[D];
static _Alignas(64) union {
    float row[EXPERTS][D];
    float panel[EXPERTS/4][D][4];
} weights;
_Static_assert(sizeof weights + sizeof norm_native_weights == WBYTES, "weight extent");
#define norm_weights ((const uint8_t *)norm_native_weights)
#define router_weights ((const uint8_t (*)[D*4])weights.row)
""",
    )
    start = src.index("static void store_be")
    end = src.index("static uint32_t pattern", start)
    src = src[:start] + """static inline float load_be(const uint8_t *p)
{
    /* Buffer is native FP32. On the N64 its representation is big-endian. */
    float value;
    memcpy(&value,p,sizeof value);
    return value;
}

""" + src[end:]
    start = src.index("static void prepare")
    end = src.index("/* Scalar mathematical control", start)
    src = src[:start] + """static void prepare(void)
{
    for (unsigned i = 0; i < D; ++i) {
        residual[i] = val(i+0x5726,0x1p-9f);
        norm_native_weights[i] = val(i+0xa470,0x1p-10f);
    }
    residual[0] = 1.0f;
    residual[1] = -1.0f;
    residual[2] = 0.0f;
    residual[3] = -0.0f;
    norm_native_weights[0] = 1.0f;
    norm_native_weights[1] = -1.0f;
}

""" + src[end:]
    return src


def common():
    return "\n".join((fixture(), base["reference"](), prior("stages.inc"),
                      (HERE / "layout.inc").read_text()))


def identities(src):
    return (src.replace("V6E,", "V6L,").replace("v6early28", "v6layout28")
            .replace("v6_early_router", "v6_router_layout").replace("be_bytes=", "weight_bytes="))


def guest():
    count = base["pinned"](base["COUNT"], "v6_consumer_count/count.h").split(
        "typedef struct { unsigned raw, early", 1
    )[0]
    sdk = "\n".join(base["support"]("sdk/" + f) for f in
                    ("crash_recovery.h", "common/t64_status.h"))
    src = prior("guest.inc").replace(
        "void (*score)(void) = arm == 'o' ? scores_interleaved : scores_exact;",
        "const stage norm = norm_for(arm), score = scores_for(arm);",
    )
    src = src.replace("norm_exact();", "norm();").replace("arm == 'p'", "post_arm(arm)")
    src = src.replace("prepare(f != 0);", "prepare();\n    fill_weights(f != 0,false);")
    src = src.replace("        cold();", "        fill_weights(f != 0,panel_arm(arm));\n        cold();")
    src = src.replace("norm_weights,sizeof norm_weights", "norm_native_weights,sizeof norm_native_weights")
    src = src.replace("router_weights,sizeof router_weights", "&weights,sizeof weights")
    return "\n".join(("#include <libdragon.h>", sdk, common(), count, identities(src)))


def host():
    src = prior("host.inc").replace("prepare(f != 0);", "prepare();\n        fill_weights(f != 0,false);")
    src = src.replace("            norm_exact();\n            const bool post = arms[a] == 'p';",
                      """            const char arm = arms[a];
            const bool panel = panel_arm(arm);
            fill_weights(f != 0,panel);
            for (unsigned e = 0; e < EXPERTS; ++e)
                for (unsigned i = 0; i < D; ++i) {
                    const float w = panel ? weights.panel[e/4][i][e%4] : weights.row[e][i];
                    if (bits(w) != bits(fixture_weight(f != 0,e,i)))
                        return 4;
                }
            norm_for(arm)();
            const bool post = post_arm(arm);""")
    return common() + identities(src.replace(
        "(arms[a] == 'o' ? scores_interleaved : scores_exact)();", "scores_for(arm)();"
    ))


if __name__ == "__main__":
    if DONOR.read_text() != prior("emit.py"):
        raise SystemExit("Pinned build donor changed")
    base = runpy.run_path(str(DONOR))
    name = sys.argv[1]
    if name == "guest":
        print(guest())
    elif name == "host":
        print(host())
    else:
        print(base["support"](name).replace("v6_early_router", "v6_router_layout")
              .replace("early_router_host", "router_layout_host").replace("Early Router", "Router Layout")
              if name == "rules" else base["support"](name))
