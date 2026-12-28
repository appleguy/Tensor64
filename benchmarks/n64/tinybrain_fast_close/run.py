"""Build the short offline FAST closure discriminator from the exact rejected guest."""
from pathlib import Path
import subprocess
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = "ec37ed2d32af62f55b3aaf7e22a5deca857e19ba"
MAC = "/Volumes/NVM/T64-build/tinybrain-fast-close-20261228"


def source(name):
    return subprocess.check_output(
        ["git", "show", f"{BASE}:benchmarks/n64/tinybrain_answer_fast/{name}"],
        cwd=HERE, text=True)


def transform(code, once):
    # Preserve all read/exit callbacks. The exit observer never touches the
    # now-locked SC aperture. The reopen observer records the original PIO once.
    code = once(code, "static void transport_cleanup_begin(void)",
                (HERE / "observe.inc").read_text() + "\nstatic void transport_cleanup_begin(void)")
    code = once(code, "    transport_cleanup_begin();", """    snapshot(&before_close);
    transport_cleanup_begin();""")
    code = once(code, "        reopen = cleanup_blocked", """        snapshot(&after_exit);
        reopen = cleanup_blocked""")
    code = once(code, """        uint32_t raw;
        fast_restored = !profile_arming && fast_off(&raw);""",
                """        fast_restored = observe_reopen();""")
    # A single FAST model read and an ordinary successor overlap in file
    # address only. Verify the native byte range against the staged prefix.
    code = once(code, "        rc = tb_init(read_model);",
                """        static _Alignas(16) unsigned char staged[1024], native[512];
        rc = !fast_available || read_model(0, staged, sizeof(staged)) ||
             read_model(0, native, sizeof(native)) || memcmp(staged, native, sizeof(native));""")
    code = once(code, 'reason = rc ? "init" : answer();', 'reason = rc ? "probe" : "checked";')
    code = once(code, "static const char *answer(void)",
                "static __attribute__((unused)) const char *answer(void)")
    start = code.index("static bool report(")
    end = code.index("#ifdef TB_N64\nint main", start)
    code = code[:start] + (HERE / "report.inc").read_text() + "\n" + code[end:]
    return once(code, '"tinybrain_fast_close", "tbaf28"', '"tinybrain_fast_close", "tbfc28"')


def donor():
    mod = ModuleType("fast_close_base")
    mod.__file__ = str(HERE.parent / "tinybrain_answer_fast/run.py")
    # Change only artifact and Ares identifiers in the build factory.
    script = source("run.py")
    script = script.replace("tinybrain_answer_fast", "tinybrain_fast_close")
    script = script.replace("TinyBrain FAST", "T64 FAST Close")
    script = script.replace("TBAF,", "TBFC,")
    exec(compile(script, mod.__file__, "exec"), vars(mod))
    mod.PIN = MAC
    mod.include = source
    original = mod.answer_source
    mod.answer_source = lambda *args: transform(original(*args), mod.once)
    return mod.donor()


if __name__ == "__main__":
    if sys.argv[1:] not in (["build"], ["ares"]):
        raise SystemExit("expected build or ares")
    donor()[sys.argv[1]]()


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.282
