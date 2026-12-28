"""Build and test the one-slot variant using the pinned .316 offline build route."""
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
PIN = "/Volumes/NVM/T64-build/tinybrain-answer-ahead-20261228"
ROM = "tinybrain_answer_ahead.z64"
FAST = "ec37ed2d32af62f55b3aaf7e22a5deca857e19ba"

spec = importlib.util.spec_from_file_location(
    "fast_donor", N64 / "tinybrain_answer_fast/run.py")
fast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fast)
# Read the donor sources by revision even if the worktree has newer revisions.
fast.include = lambda name: fast.blob(FAST, "tinybrain_answer_fast/" + name)
once = fast.once
part = fast.part


def own(name):
    return (HERE / name).read_text()


def transport(source):
    source = once(source, 'static __attribute__((noinline,noclone)) int staged_model_read(void *dst, uint32_t lba,\n'
                  '                                                               uint32_t count)',
                  "static int stage_begin(uint32_t lba, uint32_t count)")
    source = once(source, "    if (!fast_off(&status)) {",
                  """    if (!sc_idle(&status)) {
        fast_error = FAST_SD;
        return -1;
    }
    if (!fast_off(&status)) {""")
    source = once(source, "    sc_issue('s', CART, count);\n    if (!sc_join(&status)) {",
                  """    sc_issue('s', CART, count);
    return 0;
}

static int stage_finish(void *dst, uint32_t count)
{
    uint32_t status;
    if (!sc_join(&status)) {""")
    source = once(source, "static void transport_cleanup_begin(void)", own("adapter.inc") + """
static __attribute__((noinline,noclone)) int staged_model_read(void *dst, uint32_t lba,
                                                               uint32_t count)
{
    return stage_begin(lba, count) || stage_finish(dst, count) ? -1 : 0;
}

static void transport_cleanup_begin(void)""")
    source = once(source, """    if (fast_error == FAST_PREFLIGHT && fast_available) {""",
                  """    discard_ahead();
    if (cleanup_blocked)
        return;
    if (fast_error == FAST_PREFLIGHT && fast_available) {""")
    source = once(source, """    const bool fast = use_fast(fast_available, direct, (uintptr_t)dst, lba, count);
    const int rc = fast_error ? -1 : fast ? staged_model_read(dst, lba, count) :
        __real_cart_card_rd_dram(dst, lba, count);
    const uint64_t elapsed = tick() - begin;""",
                  """    const bool carried = ahead.pending;
    const bool fast = carried || use_fast(fast_available, direct, (uintptr_t)dst, lba, count);
    const int rc = fast_error ? -1 : carried ? finish_ahead(dst, lba, count, direct) :
        fast ? staged_model_read(dst, lba, count) : __real_cart_card_rd_dram(dst, lba, count);
    const uint64_t finish_ticks = tick() - begin;
    const uint64_t elapsed = finish_ticks + (carried ? ahead.issue_ticks : 0);
    if (carried) {
        ahead_finish_ticks += finish_ticks;
        if (rc)
            abandon_ahead();
    }""")
    return source


def answer(source):
    first = "static __attribute__((noinline,noclone)) int staged_model_read"
    end = "/* This entry is called only by sd_reader.c"
    source = once(source, part(source, first, end), transport(part(source, first, end)))
    source = own("ahead.h") + source
    source = once(source, "    if (profile_supported) {\n"
                  "        t64_crash_recovery_set_pre_crash_hook",
                  """    if (profile_supported && !sc_idle(&raw)) {
        fast_error = FAST_SD;
        cleanup_blocked = true;
        return false;
    }
    if (profile_supported) {
        t64_crash_recovery_set_pre_crash_hook""")

    source = once(source, '    emit("TBAF,FAST,available=',
                  '''    emit("TBAF,AHEAD,issued=%" PRIu64 ",joined=%" PRIu64 ",abandoned=%" PRIu64
         ",issue=%" PRIu64 ",finish=%" PRIu64 "\\n",
         ahead_issued, ahead_joined, ahead_abandoned, ahead_issue_ticks, ahead_finish_ticks);
    emit("TBAF,FAST,available=''')
    return source.replace("TBAF,", "TBAA,").replace("tbaf28", "tbaa28").replace(
        '"tinybrain_answer_fast"', '"tinybrain_answer_ahead"')


def reader(source):
    return own("ahead.h") + source + '''
/* The opt-in hook is a no-op for any other byte reader or unbound extent. */
int tb_project_ahead(int (*source)(uint32_t, void *, size_t),
                     uint32_t offset, void *dst, size_t size)
{
    struct ahead_request req;
    extern int tb_answer_offer(struct ahead_request);
    if (source != tb_sd_read_at || !ready ||
        !ahead_map(disk.base, disk.bytes, offset, dst, size, &req))
        return 0;
    return tb_answer_offer(req);
}
'''


def donor():
    if fast.blob(FAST, "tinybrain_answer_fast/run.py") != Path(fast.__file__).read_text():
        raise ValueError("FAST build donor drifted from .316")
    fast.PIN, fast.ROM = PIN, ROM
    # Rebind the donor target names while keeping its build and SDK route.
    import inspect
    code = inspect.getsource(fast.donor).replace(
        "tinybrain_answer_fast", "tinybrain_answer_ahead").replace("TBAF,", "TBAA,")
    scope = dict(vars(fast))
    exec(code, scope)
    result = scope["donor"]()
    base_variant = result["variant_source"]
    source = result["source"]

    def variant(unit):
        if unit.name == "tinybrain.c":
            # The only contribution from the worktree core is the guarded
            # project_as patch. The donor resolves its pinned headers.
            pinned = fast.blob(fast.CORE, "tinybrain/tinybrain.c")
            current = unit.read_text()
            guard = r"#if defined\(TB_PROJECT_AHEAD\) && !defined\(TB_HEAD_CACHE\)\n(?:.*?\n)#endif\n"
            declaration = re.search(guard, current, re.S).group()
            body = part(current, "        if (n < rows - base)", "#ifdef TB_V8\n        if (type")
            hook = "#if defined(TB_PROJECT_AHEAD) && !defined(TB_HEAD_CACHE)\n" + body
            if pinned != current.replace(declaration + "\n", "").replace(hook, ""):
                raise ValueError("Core drift outside the opt-in guards")
            expanded = source(unit)
            expanded = once(expanded, "/* A null destination", declaration + "\n/* A null destination")
            expanded = once(expanded, "#ifdef TB_V8\n        if (type == VALUE_STRIPE32)",
                            hook + "#ifdef TB_V8\n        if (type == VALUE_STRIPE32)")
            return "#define TB_PROJECT_AHEAD\n" + expanded
        raw = base_variant(unit)
        if unit.name == "answer.c":
            return answer(raw)
        if unit.name == "sd_reader.c":
            return reader(raw)
        return raw

    result["variant_source"] = variant
    return result


def host():
    env = donor()
    core = env["variant_source"](env["UNITS"]["tinybrain.o"])
    driver = own("test.c")
    source = ("#define TB_V8\nstatic void capture(int, float);\n"
              "#define TB_CAPTURE_LOGIT capture\n" + core + driver)
    transport_source = env["variant_source"](env["UNITS"]["answer.o"])
    implementation = part(transport_source, "static int stage_begin", "/* This entry is called only")
    source = once(source, "/* TRANSPORT */", implementation)
    source = once(source, "/* AHEAD */", own("ahead.h") + fast.include("policy.h"))
    source = once(source, "/* SECTORS */", fast.blob(fast.CORE, "tinybrain/sectors.h"))
    hook = part(env["variant_source"](env["UNITS"]["sd_reader.o"]),
                "/* The opt-in hook", "\n    return tb_answer_offer(req);")
    source = once(source, "/* READER */", hook + """
    if (!enable_ahead)
        return 0;
    int rc = tb_answer_offer(req);
    if (!rc && ahead.pending)
        snapshot(offset, dst);
    return rc;
}
""")
    source = once(source, "/* The opt-in hook", "static void snapshot(uint32_t, void *);\n/* The opt-in hook")
    source += env["source"](env["UNITS"]["vocab.o"])

    env["remote"]("mkdir", "-p", PIN + "/build", directory=str(Path(PIN).parent))
    command = ("clang -std=c11 -g -O1 -Wall -Wextra -Werror -Wno-unknown-attributes -Wno-unused-function "
               "-ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all "
               "-x c - -o build/test_ahead && ./build/test_ahead")
    env["remote"]("bash", "-ec", command, directory=PIN, data=source)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "host":
        host()
    else:
        donor()[mode]()
