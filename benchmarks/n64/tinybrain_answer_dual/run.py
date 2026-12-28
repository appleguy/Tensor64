"""Stream a separate two-page native answer build using the pinned .316 route."""
import importlib.util
import inspect
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
PIN = "/Volumes/NVM/T64-build/tinybrain-answer-dual-20261228"
ROM = "tinybrain_answer_dual.z64"
FAST = "ec37ed2d32af62f55b3aaf7e22a5deca857e19ba"
AHEAD = "567acc7bbe8250c926701b03107e32457cde8452"

spec = importlib.util.spec_from_file_location("fast_donor", N64 / "tinybrain_answer_fast/run.py")
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)
fast.include = lambda name: fast.blob(FAST, "tinybrain_answer_fast/" + name)
once = fast.once
part = fast.part


def own(name):
    return (HERE / name).read_text()


def transport(source):
    start = source.index("static __attribute__((noinline,noclone)) int staged_model_read")
    end = source.index("static void transport_cleanup_begin", start)
    original = source[start:end]
    body = part(original, "    uint32_t status;", "    if (!sc_join(&status))")
    body = once(body, "    if (!fast_off", """    if (!sc_idle(&status)) {
        fast_error = FAST_SD;
        return -1;
    }
    if (!fast_off""")
    body = once(body, "sc_issue('s', CART, count);",
                "sc_issue('s', CART + page * STAGE_SPAN, count);")
    pi = part(original, "    const unsigned bytes", "    return 0;")
    pi = once(pi, "fast_transfer(dst, bytes, &fast, &clocks)",
              "fast_transfer(dst, bytes, &fast, &clocks, CART + page * STAGE_SPAN)")
    impl = ("static int stage_begin(uint32_t lba, uint32_t count, unsigned page)\n{\n"
            + body + "    return 0;\n}\n\n"
            + "static int stage_pi(void *dst, uint32_t count, unsigned page)\n{\n"
            + pi + "    return 0;\n}\n\n" + own("dual.inc"))
    return source[:start] + impl + source[end:]


def answer(source):
    source = transport(source)
    source = once(source, "struct stamps *clock)\n{\n    dma_read_raw_async(dst,CART,bytes);",
                  "struct stamps *clock, uint32_t cart)\n{\n    dma_read_raw_async(dst,cart,bytes);")
    source = once(source, "fast_stamps *fast, struct stamps *clock)",
                  "fast_stamps *fast, struct stamps *clock, uint32_t cart)")
    source = once(source, "staged_pi(dst,bytes,clock)", "staged_pi(dst,bytes,clock,cart)")
    source = once(source, "    if (profile_supported) {\n"
                  "        t64_crash_recovery_set_pre_crash_hook",
                  """    if (profile_supported && !sc_idle(&raw)) {
        fast_error = FAST_SD;
        cleanup_blocked = true;
        return false;
    }
    if (profile_supported) {
        t64_crash_recovery_set_pre_crash_hook""")
    source = once(source, "static void enable_transport(void)", "static bool dual_available;\n"
                  "static void enable_transport(void)")
    source = once(source, "        cart_size >= CART_WORKSPACE + STAGE_SPAN;",
                  """        cart_size >= CART_WORKSPACE + STAGE_SPAN;
    dual_available = fast_available && cart_size >= CART_WORKSPACE + 2 * STAGE_SPAN
        && TB_DUAL_ALLOW_FAST_OVERLAP;""")
    source = once(source, "static void transport_cleanup_begin(void)\n{",
                  """static void transport_cleanup_begin(void)
{
    dual_discard();
    if (cleanup_blocked)
        return;""")
    source = once(source, """    const bool fast = use_fast(fast_available, direct, (uintptr_t)dst, lba, count);
    const int rc = fast_error ? -1 : fast ? staged_model_read(dst, lba, count) :
        __real_cart_card_rd_dram(dst, lba, count);""",
                  """    const bool leased = pending.valid || plan.valid;
    const bool fast = leased || use_fast(fast_available, direct, (uintptr_t)dst, lba, count);
    const int rc = fast_error ? -1 : fast ? dual_read(dst, lba, count, direct) :
        __real_cart_card_rd_dram(dst, lba, count);
    if (rc && (leased || fast_error))
        invalidate_dual();""")
    source = once(source, '    emit("TBAF,FAST,available=',
                  '''    emit("TBAF,DUAL,available=%u,issued=%" PRIu64 ",joined=%" PRIu64
         ",paired=%" PRIu64 ",abandoned=%" PRIu64 ",issue=%" PRIu64 "\\n",
         dual_available, dual_issued, dual_joined, dual_paired, dual_abandoned, dual_issue_ticks);
    emit("TBAF,FAST,available=''')
    return (fast.blob(AHEAD, "tinybrain_answer_ahead/ahead.h") + source).replace(
        "TBAF,", "TBAD,").replace("tbaf28", "tbad28").replace(
        '"tinybrain_answer_fast"', '"tinybrain_answer_dual"')


def hook():
    return '''
int tb_project_dual(int (*source)(uint32_t, void *, size_t),
                    uint32_t offset, void *dst, size_t size,
                    uint32_t next_offset, void *next_dst, size_t next_size)
{
    struct ahead_request current, next;
    extern int tb_dual_offer(struct ahead_request, struct ahead_request);
    if (source != tb_sd_read_at || !ready ||
        !ahead_map(disk.base, disk.bytes, offset, dst, size, &current) ||
        !ahead_map(disk.base, disk.bytes, next_offset, next_dst, next_size, &next))
        return 0;
    return tb_dual_offer(current, next);
}
'''


def core_variant():
    """Apply only the opt-in hunks, in memory, to the pinned shared core."""
    base = fast.blob(AHEAD, "tinybrain/tinybrain.c").splitlines(keepends=True)
    output = []
    cursor = 0
    patch = own("projection.patch")
    for match in re.finditer(r"^@@ -(\d+),\d+ \+\d+,\d+ @@[^\n]*\n(.*?)(?=^@@ |\Z)", patch, re.M | re.S):
        first = int(match[1]) - 1
        output += base[cursor:first]
        cursor = first
        for line in match[2].splitlines(keepends=True):
            if line == "\n":
                line = " \n"
            if line[0] in (" ", "-"):
                if base[cursor] != line[1:]:
                    raise ValueError("Projection hunk differs from the .344 core")
                cursor += 1
            if line[0] in (" ", "+"):
                output.append(line[1:])
    if not cursor:
        raise ValueError("Missing projection hunks")
    return "".join(output + base[cursor:])


def donor(overlap=False):
    if fast.blob(FAST, "tinybrain_answer_fast/run.py") != Path(fast.__file__).read_text():
        raise ValueError("FAST build donor drifted from .316")
    fast.PIN, fast.ROM = PIN, ROM
    code = inspect.getsource(fast.donor).replace(
        "tinybrain_answer_fast", "tinybrain_answer_dual").replace("TBAF,", "TBAD,")
    scope = dict(vars(fast))
    exec(code, scope)
    result = scope["donor"]()
    base_variant = result["variant_source"]
    source = result["source"]

    def variant(unit):
        if unit.name == "tinybrain.c":
            def expand(match):
                return source(unit.parent / match[1])
            expanded = re.sub(r'^#include "([^"]+)"$', expand, core_variant(), flags=re.M)
            return "#define TB_PROJECT_DUAL\n" + expanded
        raw = base_variant(unit)
        if unit.name == "answer.c":
            return f"#define TB_DUAL_ALLOW_FAST_OVERLAP {int(overlap)}\n" + answer(raw)
        if unit.name == "sd_reader.c":
            return fast.blob(AHEAD, "tinybrain_answer_ahead/ahead.h") + raw + hook()
        return raw

    result["variant_source"] = variant
    return result


def host():
    env = donor(True)
    core = env["variant_source"](env["UNITS"]["tinybrain.o"])
    transport_source = env["variant_source"](env["UNITS"]["answer.o"])
    implementation = part(transport_source, "static int stage_begin", "/* This entry is called only")
    driver = once(own("test.c"), "/* TRANSPORT */", implementation)
    driver = once(driver, "/* MAP */", fast.blob(AHEAD, "tinybrain_answer_ahead/ahead.h")
                  + fast.include("policy.h") + fast.blob(fast.CORE,"tinybrain/sectors.h"))
    driver = once(driver, "/* READER */", hook())
    body = ("#define TB_V8\nstatic void capture(int, float);\n"
            "#define TB_CAPTURE_LOGIT capture\n" + core + driver + env["source"](env["UNITS"]["vocab.o"]))
    env["remote"]("mkdir", "-p", PIN + "/build", directory=str(Path(PIN).parent))
    command = ("clang -std=c11 -O1 -g -Wall -Wextra -Werror -Wno-unused-function "
               "-Wno-unknown-attributes -ffp-contract=off -fsanitize=address,undefined "
               "-fno-sanitize-recover=all -x c - -o build/test_dual && ./build/test_dual")
    env["remote"]("bash", "-ec", command, directory=PIN, data=body)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "host":
        host()
    else:
        donor("--fast-overlap" in sys.argv[2:])[mode]()
