"""Build TBFD offline using the pinned TBFC guest and its streamed build."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CLOSE = "c0f2990f9c61b71bc454d17227f2d803c03782c6"
MAC = "/Volumes/NVM/T64-build/tinybrain-fast-drain-20261228"


def pinned(name):
    return subprocess.check_output(
        ["git", "show", f"{CLOSE}:benchmarks/n64/tinybrain_fast_close/{name}"],
        cwd=HERE, text=True)


def instrument(code, once):
    # Retain the original two reads, data comparison, cleanup and endpoint test.
    # Never turn an earlier FAST failure into an apparently clean PI sample.
    code = once(code, "static void profile_reset_pi(void)\n{\n    *PI_STATUS = 3;\n    MEMORY_BARRIER();",
                """static _Noreturn void drain_stop(const char *, uint32_t);
static void profile_reset_pi(void)
{
    drain_stop("PROFILE", *PI_STATUS);""")
    code = once(code, "static bool observe_reopen(void)",
                (HERE / "drain.inc").read_text() + "\nstatic bool observe_reopen(void)")
    code = once(code, "    o->tuple = t64_pi_read();\n    o->pi = *PI_STATUS;",
                "    o->pi = *PI_STATUS;\n    o->tuple = t64_pi_read();")
    code = once(code, "    int rc = cleanup_blocked ? -1 : __real_cart_exit();",
                """    exit_scope = true;
    int rc = cleanup_blocked ? -1 : __real_cart_exit();
    exit_scope = false;""")
    code = once(code, "    snapshot(&before_close);",
                """    snapshot(&before_close);
    if (!unsupported && (before_close.armed || (before_close.pi & 7u) ||
                         before_close.tuple != profile_boot))
        drain_stop("BEFORE", before_close.pi);""")
    code = once(code, "        snapshot(&after_exit);",
                "        snapshot(&after_exit);\n        check_exit(&after_exit);")
    code = once(code, "    snapshot(&post);",
                "    snapshot(&post);\n    check_reopen(&post);")
    code = once(code, "    pi_after = *PI_STATUS;",
                """    pi_after = *PI_STATUS;
    if (pi_after & 7u)
        drain_stop("ENDPOINT", pi_after);""")
    code = once(code, '    emit("TBFC,OFF,', r'''    emit("TBFD,DRAIN,keys=%u,first=0x%08x,last=0x%08x,reads=%u\n",
         drain.keys, (unsigned)drain.first, (unsigned)drain.last, (unsigned)drain.reads);
    emit("TBFC,OFF,''')
    code = once(code, "sampled && !before_close.armed",
                "sampled && drain.keys == 1 && drain.reads && !(drain.last & 7u) &&\n"
                "                 !(before_close.pi & 7u) && !before_close.armed")
    return code.replace("TBFC,", "TBFD,").replace("tbfc28", "tbfd28")


def donor():
    # Instantiate the previous build factory without changing its files or output.
    script = pinned("run.py").replace("tinybrain_fast_close", "tinybrain_fast_drain")
    script = script.replace("T64 FAST Close", "T64 FAST Drain").replace('"TBFC,"', '"TBFD,"')
    for name in ("observe.inc", "report.inc"):
        script = script.replace(f'(HERE / "{name}").read_text()', f'pinned("{name}")')
    scope = dict(__name__="close_base", __file__=str(HERE / "run.py"), pinned=pinned)
    exec(compile(script, "tinybrain_fast_close/run.py", "exec"), scope)
    source, transform = scope["source"], scope["transform"]

    def wrapped(name):
        data = source(name)
        if name == "run.py":
            flag = "--wrap=cart_card_wr_cart"
            if data.count(flag) != 1:
                raise ValueError("missing SDK link flags")
            data = data.replace(flag, flag + " --wrap=io_write")
        return data

    scope.update(MAC=MAC, source=wrapped,
                 transform=lambda code, once: instrument(transform(code, once), once))
    return scope["donor"]()


if __name__ == "__main__":
    if sys.argv[1:] not in (["build"], ["ares"]):
        raise SystemExit("expected build or ares")
    donor()[sys.argv[1]]()


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24.377
