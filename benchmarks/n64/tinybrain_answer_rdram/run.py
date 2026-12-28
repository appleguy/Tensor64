"""Build the separate two-RDRAM-band reader from the untouched .350 source."""
import importlib.util
import inspect
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
REV = "07b3c4105ea290260538e8d615423d712fda6593"
PIN = "/Volumes/NVM/T64-build/tinybrain-answer-rdram-20261228"
ROM = "tinybrain_answer_rdram.z64"

spec = importlib.util.spec_from_file_location("dual_donor", N64 / "tinybrain_answer_dual/run.py")
dual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dual)
once = dual.once
part = dual.part


def own(name):
    return (HERE / name).read_text()


def core(source):
    source = once(source, "static tb_reader reader;", """#include <stdbool.h>
static struct {
    uint8_t lo[64], data[BAND + SECTOR], hi[64];
} band_extra __attribute__((aligned(64)));
extern int tb_band_progress(bool terminal);
extern void tb_band_copy(void *dst, const void *src);
static tb_reader reader;""")
    source = once(source, "next_offset + next_retained, buffer + next_retained,",
                  """next_offset + next_retained,
                           (n >= current.rows - base || data != buffer ? buffer : band_extra.data)
                               + next_retained,""")
    source = once(source, "uint8_t *data = buffer;",
                  "uint8_t *data = landing ? band_extra.data : buffer;")
    source = once(source, "    float maximum = 0;\n    for (int base",
                  "    float maximum = 0;\n    unsigned landing = 0;\n    for (int base")
    source = once(source, "if (boundary && boundary != data) memcpy(data, boundary, SECTOR);",
                  "if (boundary && boundary != data) tb_band_copy(data, boundary);")
    source = once(source, "#ifdef TB_V8\n        if (type == VALUE_STRIPE32)",
                  """        const bool progressing = n < rows - base && type != VALUE_STRIPE32;
        /* Limit the amount of arithmetic between local status checks. */
        const unsigned checkpoint = count > 16 ? 1 : 16 / count;
        unsigned until_check = checkpoint;
#ifdef TB_V8
        if (type == VALUE_STRIPE32)""")
    source = once(source, "        }\n        base += n;\n        const unsigned used", """            if (progressing && j + 1 < n && !--until_check) {
                until_check = checkpoint;
                if (tb_band_progress(false))
                    return fail("Projection overlap failed");
            }
        }
        if (progressing && tb_band_progress(true))
            return fail("Projection PI retirement failed");
        landing ^= 1u;
        base += n;
        const unsigned used""")
    return source


def transport(source):
    source = once(source, "/* The logical plan lasts", "static uint64_t band_len_lo, band_idle_at;\n" + own("target.inc") +
                  "\n/* The logical plan lasts")
    source = once(source, "static bool drain_pending;", """static bool drain_pending;
static bool band_ready, band_pi_live;""")
    source = once(source, "    plan.valid = false;\n    if (pending.valid)", """    plan.valid = false;
    const bool landed = band_ready;
    band_ready = false;
    if (pending.valid)""")
    source = once(source, "        drain_pending = true;\n        ++dual_abandoned;",
                  "        drain_pending = !landed;\n        ++dual_abandoned;")
    source = once(source, "    const unsigned page = carried ? pending.page : 0;",
                  """    const bool landed = band_ready;
    band_ready = false;
    const unsigned page = carried ? pending.page : 0;""")
    source = once(source, "    if ((!carried && stage_begin(lba, count, page)) || !sc_join(&status)) {",
                  "    if (!landed && ((!carried && stage_begin(lba, count, page)) || !sc_join(&status))) {")
    source = once(source, "    if (stage_pi(dst, count, page))",
                  "    if (!landed && stage_pi(dst, count, page))")
    source = once(source, "static void dual_discard(void)\n{",
                  own("async.inc") + """
static uint64_t band_copy_count, band_copy_ticks;
void tb_band_copy(void *dst, const void *src)
{
    const uint64_t begin = tick();
    memcpy(dst, src, SD_SECTOR);
    band_copy_ticks += tick() - begin;
    ++band_copy_count;
}

static void dual_discard(void)
{
    finish_band_pi();""")
    source = once(source, "    const bool leased = pending.valid || plan.valid;",
                  "    if (band_pi_live)\n        fast_error = FAST_PI;\n"
                  "    const bool leased = pending.valid || plan.valid;")
    source = once(source, '    emit("TBAD,FAST,available=', '''    emit("TBAD,RDRAM,n=%" PRIu64 ",bytes=%" PRIu64 ",sd=%" PRIu64 ",pi=%" PRIu64
         ",work=%" PRIu64 ",tail=%" PRIu64 ",window=%" PRIu64 ",copies=%" PRIu64 ",copy=%" PRIu64 "\\n",
         band_pi_launches, band_pi_bytes, band_sd_checks, band_pi_checks,
         band_work, band_tail, band_window, band_copy_count, band_copy_ticks);
    emit("TBAD,RCLK,cpu=%" PRIu64 ",lo=%" PRIu64 ",hi=%" PRIu64 "\\n",
         band_cpu, band_pi_lo, band_pi_hi);
    emit("TBAD,FAST,available=''')
    return source


def donor(overlap):
    if dual.fast.blob(REV, "tinybrain_answer_dual/run.py") != Path(dual.__file__).read_text():
        raise ValueError(".350 build donor drifted")
    dual.own = lambda name: dual.fast.blob(REV, "tinybrain_answer_dual/" + name)
    dual.PIN, dual.ROM = PIN, ROM
    # Keep the .350 build recipe and change only its guest identity.
    factory = inspect.getsource(dual.donor).replace(
        'replace("TBAF,", "TBAD,")', 'replace("TBAF,", "TBAR,")')
    factory = once(factory, '"tinybrain_answer_fast", "tinybrain_answer_dual").replace',
                   '"tinybrain_answer_fast", "tinybrain_answer_rdram").replace')
    scope = vars(dual).copy()
    exec(factory, scope)
    result = scope["donor"](True)
    old = result["variant_source"]

    def variant(unit):
        source = old(unit)
        if unit.name == "tinybrain.c":
            return core(source)
        if unit.name == "answer.c":
            return (f"#define TB_RDRAM_OVERLAP {int(overlap)}\n" + transport(source)
                    .replace("TBAD,", "TBAR,").replace("tbad28", "tbar28")
                    .replace('"tinybrain_answer_dual"', '"tinybrain_answer_rdram"'))
        return source

    result["variant_source"] = variant
    return result


def host():
    env = donor(True)
    units = env["UNITS"]
    source = env["variant_source"]
    implementation = part(source(units["answer.o"]), "static int stage_begin", "/* This entry is called only")
    target = part(implementation, "static pipe_profile band_profile;", "/* The logical plan lasts")
    implementation = once(implementation, target, own("mock.inc"))
    test = dual.own("test.c")
    test = once(test, "static unsigned pi_progress = 4;", "static bool async_enabled, compare_async;\nstatic unsigned pi_progress = 4;")
    test = once(test, "    plan.valid = pending.valid = drain_pending = false;", """    band_ready = band_pi_live = false;
    band_pi_bytes = band_pi_launches = band_sd_checks = band_pi_checks = 0;
    band_work = band_tail = band_window = band_copy_count = band_copy_ticks = 0;
    band_cpu = band_pi_lo = band_pi_hi = 0;
    plan.valid = pending.valid = drain_pending = false;""")
    test = once(test, "    dual_available = enabled;", "    dual_available = enabled;\n"
                "    async_enabled = compare_async && enabled;\n    mock_finish_bad = 0;")
    test = once(test, "static void shapes(void)", "static void test_stream(const char *shape);\n"
                "static void shapes(void)")
    test = once(test, "assert(concurrency == 249 &&", "assert((compare_async || concurrency == 249) &&")
    for expr, shape in (("249);", "head"), ("totals.calls-2);", "attention"),
                        ("totals.calls-1);", "expert")):
        if shape != "head":
            test = once(test, "assert(concurrency == " + expr, "assert(compare_async || concurrency == " + expr)
        expr += '\n' + ("                " if shape == "expert" else "            ") + 'printf("' + shape
        test = once(test, expr, expr.replace('printf("', f'test_stream("{shape}");\n            printf("'))
    test = once(test, 'int main(void)\n{', own("test.inc") + "\nint main(void)\n{\n    rdram_pairs();")
    test = once(test, "    chains();\n    short_pair", "    chains();\n    compare_async = true;\n"
                "    shapes();\n    chains();\n    compare_async = false;\n    short_pair")
    test = once(test, "/* TRANSPORT */", "#define TB_RDRAM_OVERLAP async_enabled\n" + implementation)
    test = once(test, "/* MAP */", dual.fast.blob(dual.AHEAD, "tinybrain_answer_ahead/ahead.h")
                + dual.fast.include("policy.h") + dual.fast.blob(dual.fast.CORE, "tinybrain/sectors.h"))
    test = once(test, "/* READER */", dual.hook())
    body = ("#define TB_V8\nstatic void capture(int, float);\n#define TB_CAPTURE_LOGIT capture\n"
            + source(units["tinybrain.o"]) + test + env["source"](units["vocab.o"]))
    env["remote"]("mkdir", "-p", PIN + "/build", directory=str(Path(PIN).parent))
    command = ("clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unused-function "
               "-Wno-unknown-attributes -ffp-contract=off -fsanitize=address,undefined "
               "-fno-sanitize-recover=all -x c - -o build/test_rdram && ./build/test_rdram")
    env["remote"]("bash", "-ec", command, directory=PIN, data=body)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "host":
        host()
    else:
        donor("--rdram-overlap" in sys.argv[2:])[mode]()
