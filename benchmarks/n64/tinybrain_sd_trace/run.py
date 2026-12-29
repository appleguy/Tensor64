"""Build the bounded ordinary-SD trace from the immutable .379/.380 donor."""
import argparse
from pathlib import Path
import subprocess
import types

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
DONOR = "89e12a985ceaab9c78a3367ae77d71c38c5c916d"
BASE = "tinybrain_answer_overlap"
NAME = "tinybrain_sd_trace"
BUILD = "tbtr28"
PREFIX = "TBTR"
MAC = "/Volumes/NVM/T64-build/tinybrain-sd-trace-20261228"


def pinned(path):
    return subprocess.check_output(
        ["git", "show", f"{DONOR}:benchmarks/n64/{BASE}/{path}"],
        cwd=HERE, text=True,
    )


def donor():
    module = types.ModuleType("overlap_donor")
    module.__file__ = str(N64 / BASE / "run.py")
    for path in ("target.inc", "lease.inc", "receipt.inc", "test.inc"):
        if (N64 / BASE / path).read_text() != pinned(path):
            raise ValueError(f"Donor drift: {path}")
    exec(compile(pinned("run.py"), module.__file__, "exec"), module.__dict__)
    return module


def lease(source, edit):
    source = source.replace("TB_SERIAL", "trace_serial")
    source = edit(source, "#ifndef trace_serial\n#define trace_serial 0\n#endif", "")
    source = edit(source, "    enum edge edge;\n} pending;",
                  "    enum edge edge;\n    struct trace_request *trace;\n} pending;")
    source = edit(source, "    stock_sd_start(cart_addr(owner->page), owner->request.count);",
                  """    owner->trace = trace_request(owner->request.dst, owner->request.lba,
                                 owner->request.count, cart_addr(owner->page), owner->edge);
    trace_stamp(owner->trace, SD_LO);
    stock_sd_start(cart_addr(owner->page), owner->request.count);
    trace_stamp(owner->trace, SD_HI);""")
    source = edit(source, "    sd_live = false;\n    if (status &",
                  """    sd_live = false;
    if (owner->trace) owner->trace->status = status;
    trace_stamp(owner->trace, SD_RESULT);
    if (status &""")
    source = edit(source, "    if (pi_live || !stock_pi_start",
                  "    trace_pending_pi = owner->trace;\n    if (pi_live || !stock_pi_start")
    source = edit(source, "    const int result = stock_pi_finish();",
                  """    const int result = stock_pi_finish();
    trace_live_pi = NULL;
    if (owner->trace) owner->trace->pi_result = result;
    if (result >= 0) trace_stamp(owner->trace, PI_JOIN);""")
    source = edit(source, "    bool carried = pending.state != EMPTY;",
                  """    const int landing = tb_landing_id(dst, n * STAGE_SECTOR);
    trace_bind(landing, NULL);
    bool carried = pending.state != EMPTY;""")
    source = edit(source, "!finish_pi(&current)))\n        return -1;\n    return 0;",
                  "!finish_pi(&current)))\n        return -1;\n    trace_bind(landing, current.trace);\n    return 0;")
    return source


def core(source, edit):
    source = edit(source, "        const bool progressing = (n < rows - base || after.rows > 0);",
                  """#ifdef TB_N64
        extern void tb_trace_consume(unsigned, unsigned);
        tb_trace_consume(projection_landing, 0);
#endif
        const bool progressing = (n < rows - base || after.rows > 0);""")
    source = edit(source, "        if (progressing && tb_band_progress(true, false))",
                  """#ifdef TB_N64
        tb_trace_consume(projection_landing, 1);
        if (base + n == rows || (skip + bytes) % SECTOR == 0)
            tb_trace_consume(projection_landing, 2);
#endif
        if (progressing && tb_band_progress(true, false))""")
    source = edit(source, "            if (boundary && boundary != data) tb_band_copy(data, boundary);",
                  """            if (boundary && boundary != data) tb_band_copy(data, boundary);
#ifdef TB_N64
            if (boundary) {
                extern void tb_trace_consume(unsigned, unsigned);
                tb_trace_consume(projection_landing ^ 1u, 2);
            }
#endif""")
    source = edit(source, "static int forward(const int *ids, int count, int predict) {",
                  """#ifdef TB_N64
static bool trace_first_layer;
#endif
static int forward(const int *ids, int count, int predict) {""")
    source = edit(source, "            if (mix(i, n-first)) return -1;",
                  """            if (mix(i, n-first)) return -1;
#ifdef TB_N64
            if (trace_first_layer) return 0;
#endif""")
    return source + """
#ifdef TB_N64
static float trace_reference[TILE][D];

int tb_trace_layer(const int *ids, int count)
{
    if (count < 1 || count > TILE) return -1;
    tb_reset();
    projection_landing = 0;
    trace_first_layer = true;
    int rc = forward(ids, count, 0);
    trace_first_layer = false;
    return rc;
}

bool tb_trace_compare(int count, bool check)
{
    bool equal = true;
    for (int i = 0; i < count; ++i) {
        if (check) {
            if (memcmp(trace_reference[i], tile[i].residual, sizeof trace_reference[i]))
                equal = false;
        } else {
            memcpy(trace_reference[i], tile[i].residual, sizeof trace_reference[i]);
        }
    }
    return equal;
}
#endif
"""


def answer(source, edit):
    trace, report = (HERE / "trace.inc").read_text(), (HERE / "report.inc").read_text()
    source = edit(source, "static bool stock_pi_busy(void)", trace + "\nstatic bool stock_pi_busy(void)")
    source = edit(source, "    return (*PI_STATUS & 3u) != 0;",
                  """    const bool busy = (*PI_STATUS & 3u) != 0;
    if (!busy && trace_live_pi) trace_stamp(trace_live_pi, PI_IDLE);
    return busy;""")
    source = edit(source, "    dma_read_raw_async(dst, cart, bytes);",
                  """    trace_stamp(trace_pending_pi, PI_LO);
    dma_read_raw_async(dst, cart, bytes);
    trace_stamp(trace_pending_pi, PI_HI);
    trace_live_pi = trace_pending_pi;
    trace_pending_pi = NULL;""")
    old = pinned("lease.inc")
    source = edit(source, old, lease(old, edit))
    source = edit(source, "    bool ok = report(unsupported ? \"unsupported\" : \"sd\", reason, memory);",
                  "    bool ok = trace_report(unsupported ? \"unsupported\" : \"sd\", reason, memory);")
    source = edit(source, "#ifdef TB_N64\nint main(void)", report + "\n#ifdef TB_N64\nint main(void)")
    source = edit(source, "static const char *run(const char *path)", """
extern int tb_trace_layer(const int *, int);
extern bool tb_trace_compare(int, bool);

static const char *run_trace(void)
{
    for (trace_arm = 0; trace_arm < TRACE_ARMS; ++trace_arm) {
        struct trace_arm *a = &trace_arms[trace_arm];
        trace_serial = trace_arm == 0;
        memset(trace_landing, 0, sizeof trace_landing);
        tracing = true;
        a->lo = tick();
        a->rc = tb_trace_layer(prompt, PROMPT_COUNT);
        a->hi = tick();
        tracing = false;
        if (!a->rc) trace_match = tb_trace_compare(PROMPT_COUNT, trace_arm != 0);
        if (a->rc || fault || plan.valid || pending.state != EMPTY || sd_live || pi_live) {
            if (!fault && !a->rc) fault = BAD_PLAN;
            return "work";
        }
    }
    return "trace";
}

static const char *run(const char *path)""")
    source = edit(source, 'reason = rc ? "init" : answer();',
                  'reason = rc ? "init" : run_trace();')
    source = edit(source, 'status.verification = ok && !unsupported ? "NATIVE V8" : NULL;',
                  'status.verification = ok && !unsupported ? "V8 SD TRACE" : NULL;')
    return source


def environment(base):
    base.NAME, base.BUILD, base.PREFIX, base.MAC = NAME, BUILD, PREFIX, MAC
    env = base.environment(0x02000000)
    build_source = env["variant"]
    units = env["UNITS"]

    def variant(unit):
        s = build_source(unit)
        if unit == units["answer.o"]:
            return answer(s, base.once)
        if unit == units["tinybrain.o"]:
            return core(s, base.once)
        return s

    env["variant"] = variant
    namespace = {"subprocess": subprocess}
    stock_ares = base.blob(base.STOCK, "tinybrain_answer/run.py").split("def ares():", 1)[1]
    stock_ares = "def ares():" + stock_ares.split('if __name__ == "__main__":', 1)[0]
    stock_ares = stock_ares.replace("tinybrain_answer", NAME).replace("TBA,", PREFIX + ",")
    stock_ares = stock_ares.replace(",generated=0,positions=23", "")
    namespace.update({key: env[key] for key in ("MAC", "N64", "CORE_REF")})
    exec(stock_ares, namespace)
    env["ares"] = namespace["ares"]
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("host", "build", "ares", "check-source"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base = donor()
    if args.action == "host":
        if args.output is None:
            parser.error("host requires an output executable path")
        base.host(base.environment(0x02000000), args.output, False)
        base.host(base.environment(0x02000000, True), args.output, True)
        subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        str(HERE / "test.c"), "-o", str(args.output)], check=True)
        try:
            subprocess.run([str(args.output.resolve())], check=True)
        finally:
            args.output.unlink(missing_ok=True)
        return
    env = environment(base)
    if args.action == "check-source":
        for unit in env["UNITS"].values():
            env["variant"](unit)
    else:
        env[args.action]()


if __name__ == "__main__":
    main()
