"""Build the stream guest in memory from the published signed Q6 consumer."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_head_pipeline"
PIN = "719887ef71242baa2d4aa1a0d44bdc53fe95b12a"


def read(file):
    return (HERE / file).read_text()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one donor span: {old}")
    return source.replace(old, new)


def donor(target):
    for file in ("emit.py", "pipeline.inc", "strip.S", "host_check.inc"):
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_head_pipeline/{file}"],
            cwd=HERE, text=True,
        )
        if (DONOR / file).read_text() != pinned:
            raise ValueError(f"changed .93 donor: {file}")
    return subprocess.check_output([sys.executable, "-B", "emit.py", target], cwd=DONOR, text=True)


def guest():
    source = donor("guest")
    start = source.index("/* Inserted before the .24.10 wrapper.")
    end = source.index("extern const uint8_t strip_start[]", start)
    source = source[:start] + source[end:source.index("typedef struct {\n    raw_count raw;", end)]
    source = replace(source, "static _Alignas(16) slot returned[MAX_TILES];", """static const tile6 *live_weight;
static slot *live_return;
static float *live_result;""")
    for old, new in (
        ("reduce_tile(actual + i%rows*LANES, &returned[i],\n                packed.q6[i].halves",
         "reduce_tile(live_result + i%rows*LANES, &live_return[i],\n                live_weight[i].halves"),
        ("p.q6 ? packed.q6[tile].bytes", "p.q6 ? live_weight[tile].bytes"),
        ("submit(m->o[bank],returned[tile].words,m->out", "submit(m->o[bank],live_return[tile].words,m->out"),
        ("data_cache_hit_invalidate(returned[tile].words", "data_cache_hit_invalidate(live_return[tile].words"),
        ("packed.q6[slab*STRIP_TILES].bytes", "live_weight[slab*STRIP_TILES].bytes"),
        ("PhysicalAddr(packed.q6[i].bytes)", "PhysicalAddr(live_weight[i].bytes)"),
        ("PhysicalAddr(returned[i].words)", "PhysicalAddr(live_return[i].words)"),
        ("PhysicalAddr(packed.q6[26].bytes)", "PhysicalAddr(live_weight[26].bytes)"),
        ("PhysicalAddr(returned[26].words)", "PhysicalAddr(live_return[26].words)"),
    ):
        source = replace(source, old, new)
    source = source.replace("static bool autonom;\nenum { STRIP_TILES = 13, PIPE_CASES = 16 };",
                            "enum { STRIP_TILES = 13 };")
    source = source[:source.index("static const char implementations[]")] + source[
        source.index("_Static_assert((0x240"):]

    source = replace(source, "static unsigned completed;\n", "")
    source = replace(source, "static float actual[MAX_ROWS], expected[MAX_ROWS];", "static float expected[MAX_ROWS];")
    for unused, next_section in (
        ("static void reference(shape p)", "static int32_t value("),
        ("static void poison(void)", "#ifndef N64\nstatic void model_tile("),
        ("static uint32_t digest(", "#define count_read count"),
    ):
        start = source.index(unused)
        source = source[:start] + source[source.index(next_section,start):]
    return source.replace("V6HP,", "V6HS,") + read("stream.inc") + read("guest.inc") + "\n#endif\n"


def host():
    source = replace(donor("host"), "int main(int argc, char **argv)", "static int donor_main(int argc, char **argv)")
    return source + read("stream.inc") + read("host.inc")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        out = guest()
    elif name == "host":
        out = host()
    elif name == "rules":
        out = donor(name).replace("v6_head_pipeline", "v6_head_signed_stream").replace(
            "T64 V6 Head Pipeline", "T64 V6 Signed Stream")
    else:
        out = donor(name)
    print(out)
