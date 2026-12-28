"""Stream the pinned V6Y control and this guest through the existing build."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_value_ordered" / "emit.py"
PIN = "a86527f5264b6230365b334bf5a1942adcaf91af"
PLAN = "ci/pi/ca/pa/pa/ca/pi/ci"

GEOMETRY = """
enum { STRIPE_GROUPS = 8, STRIPE_BYTES = STRIPE_GROUPS * BLOCK,
       STRIPE_CODES = STRIPE_GROUPS * GROUP,
       BATCHES_PER_PAIR = COLS / STRIPE_CODES, BATCHES = ROWS / 2 * BATCHES_PER_PAIR };
_Static_assert(STRIDE == 816 && STRIPE_BYTES == 272 && BATCHES == 96, "SP geometry");
typedef struct {
    uint8_t before[GUARD];
    float vox[2 * STRIPE_CODES];
    uint8_t after[GUARD];
} expanded_slot;
"""

SP_ROW = r'''
        debugf("V6VP,SP,id=%u,batches=%u,in=%u,out=%u,setup=%u,code=%u,lut=%u,guard_bad=%u,words_bad=%u,idle=%u\n",
               i,impl == 'p' ? BATCHES : 0,impl == 'p' ? PAYLOAD : 0,
               impl == 'p' ? BATCHES * (unsigned)sizeof stage[0].vox : 0,
               sp_setup_count,impl == 'p' ? sp_code_bytes() : 0,
               impl == 'p' ? (unsigned)sizeof byte_float : 0,stage_guard,stage_words,idle);
'''


def once(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected donor shape: {old}")
    return src.replace(old, new)


def load_donor():
    pinned = subprocess.check_output(
        ["git", "show", f"{PIN}:benchmarks/n64/v6_value_ordered/emit.py"], cwd=HERE)
    if DONOR.read_bytes() != pinned:
        raise ValueError("V6Y donor does not match pin")
    spec = importlib.util.spec_from_file_location("value_ordered", DONOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(kind):
    module = load_donor()
    src = module.emit(kind)
    if kind == "driver":
        src = once(src, 'build v6_value_ordered.z64 </dev/null',
                   'build expand <expand.S\nbuild embed <embed.S\nbuild v6_value_ordered.z64 </dev/null')
    if kind == "rules":
        src = once(src, "\nq4 q6:", "\nexpand:")
        src = once(src, "obj/t64_status.o\nv6_value_ordered.z64:", "obj/t64_status.o obj/embed.o\nv6_value_ordered.z64:")
    if kind not in ("guest", "host"):
        return src.replace("v6-value-ordered-20261228", "v6-value-pipeline-20261228").replace(
            "v6_value_ordered", "v6_value_pipeline").replace("value_ordered_host", "value_pipeline_host")

    src = once(src, "static _Alignas(64) band current;",
               GEOMETRY + "\nstatic _Alignas(64) band current;")
    src = once(src, "} activation_pair;", """    uint8_t gap[0xc40];
    expanded_slot scratch[2];
    uint8_t tail_pad[0x2c0];
} activation_pair;
_Static_assert(offsetof(__typeof__(activation_pair), scratch) == 0x2c40, "SP cache coloring");
_Static_assert(sizeof activation_pair == 0x4000, "preserve next object cache index");
#define stage activation_pair.scratch""")
    start = src.index("static inline void convert_pair(")
    end = src.index("static float expected2", start)
    src = src[:start] + src[end:]
    start = src.index("static void __attribute__((noinline)) project_hand")
    end = src.index("static checks verify_pair", start)
    src = src[:start] + (HERE / "pipeline.inc").read_text() + """
static void (*const projects[])(void) = {project_decode, project_pipeline};

""" + src[end:]
    src = src.replace("V6Y,", "V6VP,").replace("v6ord28", "v6pipe28").replace("v6_value_ordered", "v6_value_pipeline")
    if kind == "host":
        src = once(src, "    for (unsigned k=0; k<4; ++k) {",
                   "    reset_stage();\n    if (verify_expand() || check_stage()) return 6;\n"
                   "    for (unsigned k=0; k<2; ++k) {")
        return once(src, "methods=4,logits=256", "methods=2,logits=128,expanded=49152")
    src = once(src, "CASES = 16", "CASES = 8").replace("cases=16", "cases=8")
    src = once(src, module.PLAN, PLAN)
    src = once(src, '"tcsntcsnnsctnsct"', '"cpcppcpc"')
    src = once(src, '"iiiiaaaaaaaaiiii"', '"iiaaaaii"')
    src = once(src, "projects[impl_index(impl)]", "projects[impl == 'p']")
    src = once(src, "static void fail(const char *why)\n{", "static void sp_abort(void);\nstatic void fail(const char *why)\n{\n    sp_abort();")
    src = once(src, "    prepare_pair();\n    unsigned errors = 0;",
               "    prepare_pair();\n    reset_stage();\n"
               "    data_cache_hit_writeback_invalidate(&current,sizeof current);\n"
               "    data_cache_hit_writeback_invalidate(byte_float,sizeof byte_float);\n"
               "    const unsigned expanded_bad = verify_expand();\n"
               '    if (expanded_bad || check_stage()) fail("sp_expand_oracle");\n'
               "    unsigned errors = 0;")
    src = once(src, "        open_profile();", "        reset_stage();\n        open_profile();")
    src = once(src, "        const bool ok = restored && !(c.logits|c.guards|c.inputs|pi_bad);",
               """        const unsigned stage_guard = check_stage();
        const unsigned idle = sp_idle();
        const unsigned stage_words = impl == 'p' ?
            check_words(BATCHES-2, &stage[0]) + check_words(BATCHES-1, &stage[1]) : 0;
        const bool ok = restored && idle && !(c.logits|c.guards|c.inputs|pi_bad|stage_guard|stage_words);""")
    src = once(src, '        debugf("V6VP,CHECK', SP_ROW + '        debugf("V6VP,CHECK')
    return once(src, "i,64u,c.logits,c.guards,c.inputs,pi_bad,ok);",
                "i,64u,c.logits,c.guards+stage_guard,c.inputs,pi_bad,ok);")


if __name__ == "__main__":
    print(emit(sys.argv[1]))
